"""Select expected-OCF decisions from training-only held-day or held-repeat cases."""
import argparse
import json
import numpy as np
import torch
from scipy.stats import rankdata
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import read_recording,latency_features,prepare_stimuli
from scripts.exp35_residual_metric import view
from scripts.supervise_exp32 import RUNS
from siclink.exp28_krr_assign.features import assign
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

TEMPS=(.11,.16,.20,.26,.36)


def actions(logits,u_gpu):
    candidates=[assign(logits)]
    confidence=None
    for temp in TEMPS:
        p=posterior(logits,temp)
        if temp==.20:
            confidence=p.max(1)
        with torch.no_grad():
            eu=torch.as_tensor(p,device='mps')@u_gpu.T
            candidates.append(eu.argmax(1).cpu().numpy())
    quantile=np.minimum((4*(rankdata(confidence)-.5)/len(logits)).astype(int),3)
    return np.stack(candidates,axis=1),quantile


def fit_policy(fit,kernel,task,u,u_gpu):
    totals=np.zeros((4,len(TEMPS)+1))
    ns=np.zeros(4)
    ids=np.arange(len(u))
    for i,x in enumerate(fit):
        if task=='t2':
            train=fit[:i]+fit[i+1:]
            _,_,logits=view(train,x,kernel,None)
        else:
            rep=i%3
            train=[np.delete(y,rep,axis=1) for y in fit]
            _,_,logits=view(train,x[:,rep:rep+1],kernel,i)
        cand,bins=actions(logits,u_gpu)
        value=u[cand,ids[:,None]]
        for b in range(4):
            subset=value[bins==b]
            totals[b]+=subset.sum(0)
            ns[b]+=len(subset)
    global_score=totals.sum(0)/ns.sum()
    scores=(totals+250*global_score)/(ns[:,None]+250)
    return int(global_score.argmax()),scores.argmax(1)


def run(fold,tasks):
    assert torch.backends.mps.is_available()
    paths=load_paths()
    out=RUNS/'exp41_decision_calibration'
    pix=((np.load(paths.official/'train/pictures.npz')['images']>=128)*255).astype('B')
    # Reproduce the canonical split using original antialiased intensity for clustering.
    sp=make_fold_splits(np.load(paths.official/'train/pictures.npz')['images'],seed=0)[fold]
    ids=sp.seen_targets
    assert (len(ids),len(sp.unseen_targets),3*len(ids))==(2408,340,7224)
    from scripts.exp40_expected_utility import utility
    u=utility(pix,ids,fold,RUNS/'exp40_expected_utility')
    u_gpu=torch.tensor(np.asarray(u),device='mps')
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    entries=json.loads((paths.official/'catalog.json').read_text())['blocks']
    from zipfile import BadZipFile
    memo=ExactPairOCFMemo(RUNS/'exp32_closed'/'exact_pairs.npz')
    try:
        recent=ExactPairOCFMemo(RUNS/'exp40_expected_utility'/'exact_pairs.npz')
        memo._dict.update(recent._dict)
    except (EOFError,OSError,ValueError,BadZipFile):
        pass
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    rows={(t,a):[] for t in tasks for a in ['global','adaptive']}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(paths.official,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,n)))[0][ids] for n in [*sp.train_sessions,sp.heldout_session]]
        train=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit=[latency_features(x,p) for x,p in zip(train,profiles)]
        for task in tasks:
            common,binned=fit_policy(fit,kernel,task,u,u_gpu)
            print('policy',fold,mouse,task,common,binned.tolist(),flush=True)
            obs=[(None,latency_features(raw[-1],np.mean(profiles,0)))] if task=='t2' else [
                 (i,latency_features(x[:,3:4],p)) for i,(x,p) in enumerate(zip(raw[:3],profiles))]
            predicted={'global':[],'adaptive':[]}
            for i,x in obs:
                logits=view(fit,x,kernel,i)[2]
                cand,bins=actions(logits,u_gpu)
                predicted['global'].extend(ids[cand[:,common]])
                predicted['adaptive'].extend(ids[cand[np.arange(len(cand)),binned[bins]]])
            with np.load(RUNS/'exp32_challenger'/f'{task}_latency_combo_f{fold}.npz') as z:
                truth=z[f'truth{mi}']
                base=z[f'scores{mi}']
            for arm,pred in predicted.items():
                s=eval_ocf_closed_bank(np.asarray(pred),truth,pix,memo,n_workers=6)
                # Generate the fixed-sharp comparator if its canonical run hasn't
                # produced this fold; it is fully specified and uses the same utility.
                path=RUNS/'exp40_expected_utility'/f'{task}_sharp_f{fold}_{mouse}.npz'
                if path.exists():
                    with np.load(path) as z:
                        assert np.array_equal(truth,z['truth'])
                        sharp=z['scores']
                else:
                    sharp_pred=[]
                    for i,q in obs:
                        l=view(fit,q,kernel,i)[2]
                        pp=posterior(l,.20)
                        sharp_pred.extend(ids[np.argmax(pp@u.T,axis=1)])
                    sharp=eval_ocf_closed_bank(np.asarray(sharp_pred),truth,pix,memo,n_workers=6)
                vals=[v.reshape(-1,len(ids)).mean(0) for v in (s,base,sharp)]
                rows[task,arm].append(vals)
                np.savez_compressed(out/f'{task}_{arm}_f{fold}_{mouse}.npz',pred=pred,truth=truth,scores=s)
                print(task,arm,mi,float(np.mean(s-base)),float(np.mean(s-sharp)),flush=True)
    for (task,arm),values in rows.items():
        a,b,c=np.mean(values,axis=0)
        r=dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=41),
               versus_sharp=paired_sample_bootstrap_z(a,c,seed=42))
        (out/f'{task}_{arm}_f{fold}.json').write_text(json.dumps(r,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True)
    p.add_argument('--tasks',nargs='+',required=True)
    a=p.parse_args()
    run(a.fold,a.tasks)
