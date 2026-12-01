"""Regress contour utility directly from neural response, using only source repeats."""
import argparse
import json
import numpy as np
from scipy.linalg import solve
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import prepare_stimuli,read_recording,latency_features
from scripts.exp32_day_mixture import source_weights
from scripts.exp35_residual_metric import view
from scripts.exp40_portable import corrected_utility
from scripts.supervise_exp32 import RUNS,launch
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp47_direct_reward'
def direct_reward(fit,query,session,utility):
    train=[2*np.sqrt(x+.375) for x in fit]
    held=2*np.sqrt(query+.375)
    if session is None:
        weights=source_weights(train,held)
    else:
        weights=np.full(len(fit),.25/len(fit))
        weights[session]+=.75
    # Standardize to the same three-repeat variance as the source means.
    reps=query.shape[1];train_reps=fit[0].shape[1]
    inputs=[];weighted_cov=None
    for i,x in enumerate(train):
        scale=np.maximum(x.mean(1).std(0),.08)
        z=(x-x.mean((0,1)))/scale
        m=z.mean(1)
        e=(z-m[:,None]).reshape(-1,m.shape[1])
        noise=e.T@e/(len(m)*(train_reps-1))
        cov=m.T@m/len(m)+(1/reps-1/train_reps)*noise
        weighted_cov=weights[i]*cov if i==0 else weighted_cov+weights[i]*cov
        inputs.append(m)
    if session is None:
        var=held.mean(1).var(0)+held.var(1,ddof=1).mean(0)*(1/train_reps-1/reps)
        q=(held.mean(1)-held.mean((0,1)))/np.sqrt(np.maximum(var,.08**2))
    else:
        x=train[session]
        q=(held.mean(1)-x.mean((0,1)))/np.maximum(x.mean(1).std(0),.08)
    mean=np.tensordot(weights,np.asarray(inputs),axes=1)
    prior=utility.mean(1)
    cross=mean.T@(utility-prior[:,None]).T/len(mean)
    cov=weighted_cov+.35*np.diag(np.maximum(np.diag(weighted_cov),.1))+.05*np.eye(mean.shape[1])
    return (prior+q@solve(cov,cross,assume_a='pos')).astype('f')

def run(f,arms):
    d=load_paths().official
    img=np.load(d/'train/pictures.npz')['images']
    pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f]
    ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),3*len(ids))==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z:
        single=corrected_utility(u,dict(z))
    blocks=json.loads((d/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp43_matrix_completion'/'exact_pairs.npz')
    memo.path=OUT/'pairs.npz'
    if memo.path.exists(): memo.load()
    rows={(t,m):[] for t,m in arms}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(d,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[a[:,:3] for a in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit=[latency_features(x,p) for x,p in zip(train,profiles)]
        for t in sorted(set(t for t,m in arms)):
            utility,temp,src,arm=(u,.2,'exp40_expected_utility','sharp') if t=='t2' else (single,.36,'exp43_matrix_completion','factor')
            obs=[(None,latency_features(raw[-1],np.mean(profiles,0)))] if t=='t2' else [(j,latency_features(x[:,3:4],p)) for j,(x,p) in enumerate(zip(raw[:3],profiles))]
            chosen={m:[] for task,m in arms if task==t}
            control=[]
            for j,q in obs:
                reward=posterior(view(fit,q,kernel,j)[2],temp)@utility.T
                direct=direct_reward(fit,q,j,utility)
                control.extend(ids[np.argmax(reward,axis=1)])
                for m in chosen:
                    chosen[m].extend(ids[np.argmax((1-m)*reward+m*direct,axis=1)])
            with np.load(RUNS/src/f'{t}_{arm}_f{f}_{mouse}.npz') as z:
                np.testing.assert_array_equal(control,z['pred'])
                truth=z['truth'];base=z['scores']
            for m,pred in chosen.items():
                vals=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=4)
                rows[t,m].append((vals.reshape(-1,len(ids)).mean(0),base.reshape(-1,len(ids)).mean(0)))
                np.savez_compressed(OUT/f'{t}_{m:.2f}_f{f}_{mouse}.npz',scores=vals,truth=truth,pred=pred)
    for (t,m),pair in rows.items():
        a,b=np.mean(pair,axis=0)
        (OUT/f'{t}_{m:.2f}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=47)),indent=2))

def queue():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('Direct ridge regression of directed contour utility on variance-stabilized neural response. Estimate the held-query response covariance from source repeats, add a 35% diagonal penalty, combine with the balanced posterior at 35% or 70% linear weight. Full-fold reference is the promoted forest on Task 2 and its rank-eight correction on Task 3. Qualify on +0.30 on both discovery folds and verify on both confirmation folds. Session weights use covariance on Task 2 and 75% local on Task 3. Data, bins and splits as in exp40.\n')
    arms=[(t,m) for t in ('t2','t3') for m in (.35,.70)]
    for f in range(4):
        if not launch(['scripts/exp47_direct_reward.py','--fold',str(f),'--arms',*[f'{t}/{m}' for t,m in arms]],OUT/f'f{f}.log'): return
        if f==1:
            nxt=[]
            for task in ('t2','t3'):
                opts={m:min(json.loads((OUT/f'{t}_{m:.2f}_f{i}.json').read_text())['delta_mean'] for i in (0,1)) for t,m in arms if t==task}
                best=max(opts,key=opts.get)
                if opts[best]>=.30: nxt.append((task,best))
            arms=nxt
            if not arms: break
    (OUT/'finished').touch()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fold',type=int);p.add_argument('--arms',nargs='+')
    a=p.parse_args()
    if a.fold is None: queue()
    else: run(a.fold,[(v.split('/')[0],float(v.split('/')[1])) for v in a.arms])
