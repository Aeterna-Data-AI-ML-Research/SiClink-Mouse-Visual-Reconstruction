"""Integrate uncertainty in source templates by leaving out each training repeat."""
import json
import sys
import numpy as np
from scipy.linalg import eigh,solve
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence,signed_templates
from scripts.exp32_promoted import prepare_stimuli,read_recording
from scripts.exp35_residual_metric import view
from scripts.exp40_portable import corrected_utility
from scripts.exp50_temporal_filters import time_bank,time_components,score_time
from scripts.supervise_exp32 import RUNS,launch
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp61_template_bagging'
def run(f,arms):
    root=load_paths().official;img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),len(ids)*3)==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z: single=corrected_utility(u,dict(z))
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp50_reliable_time'/'pairs.npz');memo.path=OUT/'pairs.npz'
    if memo.path.exists():memo.load()
    results={arm:[] for arm in arms}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in entries if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[a[:,:3] for a in raw[:3]];profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        pairs=[time_bank(x,p) for x,p in zip(train,profiles)];fit=[x for x,y in pairs];days=[y for x,y in pairs]
        replicas=[([np.delete(x,i,axis=1) for x in fit],[np.delete(y,i,axis=1) for y in days]) for i in range(3)]
        for t in sorted(set(t for t,m in arms)):
            filt=time_components(days,t)
            secondary=[(fa,da,time_components(da,t)) for fa,da in replicas]
            obs=[(None,time_bank(raw[-1],np.mean(profiles,0)))] if t=='t2' else [(i,time_bank(x[:,3:4],p)) for i,(x,p) in enumerate(zip(raw[:3],profiles))]
            coeff,temp,utility=(.75,.2,u) if t=='t2' else (.35,.36,single)
            arm=f'{coeff:.2f}';chosen={m:[] for task,m in arms if task==t};base=[]
            for j,(q,y) in obs:
                l=add_evidence(view(fit,q,kernel,j)[2],score_time(days,filt,y,kernel,j),coeff)
                primary=posterior(l,temp)
                base.extend(ids[np.argmax(primary@utility.T,axis=1)])
                bag=np.mean([posterior(add_evidence(view(fa,q,kernel,j)[2],score_time(da,filters,y,kernel,j),coeff),temp) for fa,da,filters in secondary],axis=0)
                for m in chosen:
                    chosen[m].extend(ids[np.argmax(((1-m)*primary+m*bag)@utility.T,axis=1)])
            with np.load(RUNS/'exp50_reliable_time'/f'{t}_{arm}_f{f}_{mouse}.npz') as z:
                np.testing.assert_array_equal(base,z['pred']);truth=z['truth'];ref=z['scores']
            for m,pred in chosen.items():
                scores=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=4)
                results[t,m].append((scores.reshape(-1,len(ids)).mean(0),ref.reshape(-1,len(ids)).mean(0)))
                np.savez_compressed(OUT/f'{t}_{m:.2f}_f{f}_{mouse}.npz',scores=scores,pred=pred,truth=truth)
    for (t,m),pair in results.items():
        a,b=np.mean(pair,axis=0)
        (OUT/f'{t}_{m:.2f}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),
            **paired_sample_bootstrap_z(a,b,seed=61)),indent=2))
def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('On complete Task 2 and Task 3 folds, hold out each source repeat in turn and refit temporal filters, transformed mean templates, noise covariance and session weights. Average the three resulting posteriors and mix at 0.35 or 0.70 with the full fit, preserving the primary canonical decision and OCF action bank. Training-only template uncertainty, both mice, all validation observations. Require +0.50 on both discovery folds and confirmation on both reserve folds.\n')
    arms=[(t,m) for t in ('t2','t3') for m in (.35,.70)]
    for f in range(4):
        if not launch(['scripts/exp61_template_bagging.py',str(f),*[f'{t}/{m}' for t,m in arms]],OUT/f'f{f}.log'):return
        if f==1:
            nxt=[]
            for task in ('t2','t3'):
                gains={m:min(json.loads((OUT/f'{t}_{m:.2f}_f{i}.json').read_text())['delta_mean'] for i in (0,1)) for t,m in arms if t==task}
                best=max(gains,key=gains.get)
                if gains[best]>=.50:nxt.append((task,best))
            arms=nxt
            if not arms:break
    (OUT/'finished').touch()
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]),[(s.split('/')[0],float(s.split('/')[1])) for s in sys.argv[2:]])
    else:main()
