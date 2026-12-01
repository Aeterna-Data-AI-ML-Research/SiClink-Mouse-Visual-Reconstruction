"""Predict low-rank contour utility from spikes and preserve the identity bonus."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from sklearn.utils.extmath import randomized_svd
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import prepare_stimuli,read_recording,latency_features
from scripts.exp35_residual_metric import view
from scripts.exp40_portable import corrected_utility
from scripts.supervise_exp32 import RUNS,launch
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp48_neural_reward'
def standard(x):
    z=2*np.sqrt(x+.375)
    return ((z-z.mean((0,1)))/np.maximum(z.std((0,1)),.10)).astype('f')

def train_model(fit,utility,task,dest):
    # Baseline posterior keeps all fine-scale and exact-identity effects.
    # The neural model replaces only the first 64 identity-neutral directions.
    matrix=utility.T.copy()
    np.fill_diagonal(matrix,55.)
    matrix-=matrix.mean(0)
    _,_,axes=randomized_svd(matrix,n_components=64,n_iter=4,random_state=48)
    labels=matrix@axes.T
    scales=np.maximum(labels.std(0),1)
    targets=torch.tensor(labels/scales,device='mps')
    inp=torch.tensor(np.stack([standard(x) for x in fit]),device='mps')
    d=inp.shape[-1]
    torch.manual_seed(48)
    model=nn.Sequential(nn.Linear(d,640),nn.LayerNorm(640),nn.SiLU(),nn.Dropout(.25),
                        nn.Linear(640,640),nn.LayerNorm(640),nn.SiLU(),nn.Dropout(.25),
                        nn.Linear(640,64)).to('mps')
    params=sum(x.numel() for x in model.parameters())
    assert params>=300000 and inp.shape[1:3]==(2408,3)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.00055,weight_decay=.025)
    rng=np.random.default_rng(48)
    weights=torch.tensor(np.sqrt(scales/scales.mean()),device='mps')
    losses=[]
    for epoch in range(14):
        epoch_losses=[]
        for _ in range(64):
            ids=torch.as_tensor(rng.integers(0,2408,256),device='mps')
            ses=torch.as_tensor(rng.integers(0,len(fit),256),device='mps')
            trials=inp[ses,ids]
            rep=rng.integers(0,3)
            x=trials[:,rep] if task=='t3' else (.5*(trials[:,rep]+trials[:,(rep+1)%3]) if rng.random()<.5 else trials.mean(1))
            x=nn.functional.dropout(x,p=.10,training=True)
            pred=model(x)
            loss=((pred-targets[ids]).square()*weights).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            epoch_losses.append(loss.detach())
        losses.append(float(torch.stack(epoch_losses).mean().cpu()))
    assert np.isfinite(losses).all() and losses[-1]<losses[0],losses
    dest.write_text(json.dumps(dict(seed=48,device='mps',params=params,loss=losses),indent=2))
    return model.eval(),axes,labels,scales

def run(f,arms):
    assert torch.backends.mps.is_available()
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
            model,axes,labels,scales=train_model(fit,utility,t,OUT/f'{t}_{mouse}_f{f}_train.json')
            chosen={m:[] for task,m in arms if task==t}
            control=[]
            for j,q in obs:
                prob=posterior(view(fit,q,kernel,j)[2],temp)
                reward=prob@utility.T
                if j is None:
                    x=standard(q).mean(1)
                else:
                    z=2*np.sqrt(fit[j]+.375)
                    x=((2*np.sqrt(q+.375)-z.mean((0,1)))/np.maximum(z.std((0,1)),.10)).mean(1)
                with torch.no_grad():
                    pred=model(torch.tensor(x.astype('f'),device='mps')).cpu().numpy()*scales
                repair=(pred-prob@labels)@axes
                control.extend(ids[np.argmax(reward,axis=1)])
                for m in chosen:
                    chosen[m].extend(ids[np.argmax(reward+m*repair,axis=1)])
            with np.load(RUNS/src/f'{t}_{arm}_f{f}_{mouse}.npz') as z:
                np.testing.assert_array_equal(control,z['pred'])
                truth=z['truth'];base=z['scores']
            for m,pred in chosen.items():
                vals=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=4)
                rows[t,m].append((vals.reshape(-1,len(ids)).mean(0),base.reshape(-1,len(ids)).mean(0)))
                np.savez_compressed(OUT/f'{t}_{m:.2f}_f{f}_{mouse}.npz',scores=vals,truth=truth,pred=pred)
    for (t,m),pair in rows.items():
        a,b=np.mean(pair,axis=0)
        (OUT/f'{t}_{m:.2f}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=48)),indent=2))

def queue():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('Train a two-hidden-layer 640-unit neural decoder locally on MPS per task, fold and mouse. It predicts 64 utility coordinates from source sessions and repeats. Preserve posterior identity bonuses and remaining shape directions. Test residual weights 0.35 and 0.70 with exact full-fold validation. Qualify on +0.30 both discovery folds. Compare with the forest on T2, rank-eight corrected forest on T3. Seeds 48, 14 epochs, 64 updates per epoch, 256 source samples per training batch. All validation rows.\n')
    arms=[(t,m) for t in ('t2','t3') for m in (.35,.70)]
    for f in range(4):
        if not launch(['scripts/exp48_neural_reward.py','--fold',str(f),'--arms',*[f'{t}/{m}' for t,m in arms]],OUT/f'f{f}.log'): return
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
