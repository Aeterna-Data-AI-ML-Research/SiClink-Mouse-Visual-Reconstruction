"""Source-estimated temporal features with repeat and cross-session reliability."""
import argparse
import json
import numpy as np
from scipy.linalg import eigh,solve
from scripts.exp32_day_mixture import source_weights
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence,signed_templates
from scripts.exp32_latency import align
from scripts.exp32_promoted import prepare_stimuli,read_recording
from scripts.exp35_residual_metric import view
from scripts.exp40_portable import corrected_utility
from scripts.supervise_exp32 import RUNS,launch
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp50_reliable_time'
from scripts.exp50_temporal_filters import time_bank,time_components,project,score_time

def run(f,arms):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),len(ids)*3)==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z: single=corrected_utility(u,dict(z))
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp43_matrix_completion'/'exact_pairs.npz')
    memo.path=OUT/'pairs.npz'
    if memo.path.exists():memo.load()
    rows={arm:[] for arm in arms}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[a[:,:3] for a in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit,days=zip(*[time_bank(x,p) for x,p in zip(train,profiles)])
        fit=list(fit)
        for t in sorted(set(t for t,m in arms)):
            utility,temp,src,arm=(u,.2,'exp40_expected_utility','sharp') if t=='t2' else (single,.36,'exp43_matrix_completion','factor')
            filt=time_components(days,t)
            obs=[(None,time_bank(raw[-1],np.mean(profiles,0)))] if t=='t2' else [(j,time_bank(x[:,3:4],p)) for j,(x,p) in enumerate(zip(raw[:3],profiles))]
            chosen={m:[] for task,m in arms if task==t}
            control=[]
            for j,(q,y) in obs:
                l=view(fit,q,kernel,j)[2]
                aux=score_time(days,filt,y,kernel,j)
                control.extend(ids[np.argmax(posterior(l,temp)@utility.T,axis=1)])
                for m in chosen:
                    chosen[m].extend(ids[np.argmax(posterior(add_evidence(l,aux,m),temp)@utility.T,axis=1)])
            with np.load(RUNS/src/f'{t}_{arm}_f{f}_{mouse}.npz') as z:
                np.testing.assert_array_equal(control,z['pred']);truth=z['truth'];base=z['scores']
            for m,pred in chosen.items():
                vals=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=4)
                rows[t,m].append((vals.reshape(-1,len(ids)).mean(0),base.reshape(-1,len(ids)).mean(0)))
                np.savez_compressed(OUT/f'{t}_{m:.2f}_f{f}_{mouse}.npz',scores=vals,truth=truth,pred=pred)
    for (t,m),pair in rows.items():
        a,b=np.mean(pair,axis=0)
        (OUT/f'{t}_{m:.2f}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=50)),indent=2))

def queue():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('Learn three reliable temporal coordinates per neuron from eight smooth filters on the aligned 10-ms spike histogram. Use across-day covariance for Task 2 and a 50/50 mixture with corrected within-day signal for Task 3. Fuse with the frozen likelihood with strengths 0.35 or 0.75. Same complete folds and decision rule as exp44/43. Require +0.30 on both discovery folds to confirm, compare both reserve folds.\n')
    arms=[(t,m) for t in ('t2','t3') for m in (.35,.75)]
    for f in range(4):
        if not launch(['scripts/exp50_reliable_time.py','--fold',str(f),'--arms',*[f'{t}/{m}' for t,m in arms]],OUT/f'f{f}.log'):return
        if f==1:
            nxt=[]
            for task in ('t2','t3'):
                opts={m:min(json.loads((OUT/f'{t}_{m:.2f}_f{i}.json').read_text())['delta_mean'] for i in (0,1)) for t,m in arms if t==task}
                best=max(opts,key=opts.get)
                if opts[best]>=.30:nxt.append((task,best))
            arms=nxt
            if not arms:break
    (OUT/'finished').touch()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fold',type=int);p.add_argument('--arms',nargs='+')
    a=p.parse_args()
    if a.fold is None:queue()
    else:run(a.fold,[(v.split('/')[0],float(v.split('/')[1])) for v in a.arms])
