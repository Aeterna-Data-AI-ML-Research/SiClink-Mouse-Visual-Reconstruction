"""Marginalize uncertainty about a single unreliable repeat in four-trial held-day groups."""
import json
import sys
import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from scripts.exp32_promoted import read_recording,prepare_stimuli
from scripts.exp35_residual_metric import view
from scripts.exp50_temporal_filters import time_bank,time_components,score_time
from scripts.supervise_exp32 import RUNS,launch
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp59_repeat_mixture'
def run(f,arms):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),len(ids)*3)==(340,2408,7224)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    utility=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp50_reliable_time'/'pairs.npz')
    memo.path=OUT/'pairs.npz'
    if memo.path.exists():memo.load()
    results={arm:[] for arm in arms}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[a[:,:3] for a in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        aligned=[time_bank(x,p) for x,p in zip(train,profiles)]
        fit=[x for x,y in aligned];days=[y for x,y in aligned];filt=time_components(days,'t2')
        obs,temporal=time_bank(raw[-1],np.mean(profiles,0))
        def probabilities(q,y,temp):
            return posterior(add_evidence(view(fit,q,kernel,None)[2],score_time(days,filt,y,kernel,None),.75),temp)
        full=probabilities(obs,temporal,.20)
        dropped=np.stack([probabilities(np.delete(obs,i,axis=1),np.delete(temporal,i,axis=1),.22) for i in range(4)])
        # Concentrated remaining evidence gives more mass to the hypothesis that
        # the excluded repeat was contaminated. No validation labels enter weights.
        conc=np.sum(dropped**2,axis=2)
        weights=np.sqrt(np.maximum(conc,.0001));weights/=weights.sum(0)
        mixture=np.sum(dropped*weights[:,:,None],axis=0)
        with np.load(RUNS/'exp50_reliable_time'/f't2_0.75_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(ids[np.argmax(full@utility.T,axis=1)],z['pred'])
            truth=z['truth'];base=z['scores']
        for arm in arms:
            prob=(1-arm)*full+arm*mixture
            chosen=ids[np.argmax(prob@utility.T,axis=1)]
            scores=eval_ocf_closed_bank(chosen,truth,pix,memo,n_workers=4)
            results[arm].append((scores,base))
            np.savez_compressed(OUT/f't2_{arm:.2f}_f{f}_{mouse}.npz',scores=scores,pred=chosen,truth=truth)
    for arm,pair in results.items():
        a,b=np.mean(pair,axis=0)
        (OUT/f't2_{arm:.2f}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),
            **paired_sample_bootstrap_z(a,b,seed=59)),indent=2))
def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('Held-day Task 2, four authentic repeats. Estimate one full posterior and four leave-one-repeat-out posteriors at 0.22, weighted by remaining posterior concentration. Compare contamination probabilities 0.30 and 0.60 to the final 0.20 full posterior, retaining the same contour action bank. Complete both 2,408-glyph folds and both mice. Advance only if the same arm gains +0.50 on both discovery folds, then confirm both reserve folds.\n')
    arms=[.3,.6]
    for f in range(4):
        if not launch(['scripts/exp59_repeat_mixture.py',str(f),*map(str,arms)],OUT/f'f{f}.log'):return
        if f==1:
            gains={m:min(json.loads((OUT/f't2_{m:.2f}_f{i}.json').read_text())['delta_mean'] for i in (0,1)) for m in arms}
            best=max(gains,key=gains.get)
            if gains[best]<.50:break
            arms=[best]
    (OUT/'finished').touch()
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]),list(map(float,sys.argv[2:])))
    else:main()
