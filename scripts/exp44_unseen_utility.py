"""Full-fold unseen-glyph decisions under learned contour utility."""
import argparse
import json
import numpy as np
from scripts.exp32_expected_ocf import decode
from scripts.exp32_promoted import read_recording,latency_features,refine_unseen
from scripts.exp39_spatial_gaussian import SpatialEvidence,spatial_operators,make_kernel,rich_features
from scripts.exp40_expected_utility import utility
from scripts.exp40_portable import pair_utility_matrix
from scripts.supervise_exp32 import RUNS,launch
from siclink.exp28_krr_assign.features import krr,reliability
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp44_unseen_utility'
def run(f,temps,alternative=None,out=OUT):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images']
    pix=((img>=128)*255).astype('B')
    folds=make_fold_splits(img,seed=0)
    if f<4:
        sp=folds[f]
        ids,u,days,nr=sp.seen_targets,sp.unseen_targets,sp.train_sessions,3
        forestdir=RUNS/'exp40_expected_utility'
    else:
        pool=np.setdiff1d(np.arange(len(img)),np.concatenate([s.unseen_targets for s in folds]))
        u=np.random.default_rng(3205).permutation(pool)[680+340*(f-4):680+340*(f-3)]
        ids=np.setdiff1d(np.arange(len(img)),u)
        days=['session1','session2','session3','session4']
        nr=4
        forestdir=OUT
        utility(pix,ids,f,OUT,export=True)
    assert (len(u),len(ids))==(340,2408)
    with np.load(forestdir/f'forest_f{f}.npz') as z:
        U=pair_utility_matrix(pix[u],dict(z))
    bank=pix.astype('f')/255
    kernel=make_kernel(rich_features(bank),ids,u)
    ops=spatial_operators(bank,ids,u,kernel)
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    ref=np.load(RUNS/'exp39_spatial_gaussian'/f't1_spatial_latency_f{f}.npz') if f<4 else None
    memo=ExactPairOCFMemo(RUNS/'exp32_overnight'/'exact_pairs.npz')
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    grouped={temp:[] for temp in temps}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and
                (e['mouse'],e['session'])==(mouse,day)))[0] for day in days]
        tr=[x[ids,:nr] for x in raw]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in tr]
        fit=[latency_features(x,p) for x,p in zip(tr,profiles)]
        model=SpatialEvidence(fit,kernel,ops)
        means=[x.mean(1) for x in fit]
        gains=[m.mean(0) for m in means]
        pu=krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],0),kernel)[1]
        w=[reliability(m,x[:,0],kernel,power=.5) for m,x in zip(means,fit)]
        truth=np.stack([u[np.random.default_rng(3200+100*f+10*mi+i).permutation(len(u))] for i in range(len(days))])
        if ref is not None:
            np.testing.assert_array_equal(truth.ravel(),ref[f'truth{mi}'])
        trials=[latency_features(x[t],p) for x,t,p in zip(raw,truth,profiles)]
        aux=[model.score(x,i,w[i],True) for i,x in enumerate(trials)]
        rate=[.5*(krr(m,kernel)[1]+pu*g) for m,g in zip(means,gains)]
        hard,logits=refine_unseen([x.sum(1) for x in trials],rate,w,aux,4,return_logits=True)
        hard=u[np.concatenate(hard)]
        if ref is not None:
            np.testing.assert_array_equal(hard,ref[f'pred{mi}'])
        hard_scores=eval_ocf_closed_bank(hard,truth.ravel(),pix,memo,n_workers=4)
        baseline=np.take_along_axis(hard_scores.reshape(truth.shape),np.argsort(truth,axis=1),axis=1).mean(0)
        for temp in temps:
            control=u[np.concatenate([decode(x,U,.22) for x in logits])] if alternative else None
            if alternative:
                with np.load(OUT/f't0.22_f{f}_mice{mi+1}.npz') as previous:
                    np.testing.assert_array_equal(previous['pred'],control)
                    baseline=previous['scores']
                chosen=alternative([x.sum(1) for x in trials],rate,w,aux,U,4,temp,logits)
            else:
                chosen=[decode(x,U,temp) for x in logits]
            preds=u[np.concatenate(chosen)]
            vals=eval_ocf_closed_bank(preds,truth.ravel(),pix,memo,n_workers=4)
            scores=np.take_along_axis(vals.reshape(truth.shape),np.argsort(truth,axis=1),axis=1).mean(0)
            grouped[temp].append((scores,baseline))
            np.savez_compressed(out/f't{temp:.2f}_f{f}_mice{mi+1}.npz',pred=preds,scores=scores,truth=truth.ravel())
    for temp in temps:
        a,b=np.mean(grouped[temp],axis=0)
        if f>=4 and alternative is None:
            original=json.loads((RUNS/'exp39_spatial_gaussian'/f't1_f{f}.json').read_text())
            assert abs(float(b.mean())-original['ocf'])<.001
        (out/f't{temp:.2f}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=44)),indent=2))
    memo.save()

def supervise():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('Use the last spatial cross-session assignment logits to maximize held-glyph expected OCF. Freeze 0.12 and 0.22. Select the larger minimum gain across discovery folds if at least +0.50 on each. Require positive effects on both reserve and both fresh 340-glyph sets. Full original folds, two mice, original 10-ms data and 4 validation repeats. RNGs and permutations identical to exp39.\n')
    temps=[.12,.22]
    for f in range(6):
        if not all((OUT/f't{t:.2f}_f{f}.json').exists() for t in temps) and not launch(['scripts/exp44_unseen_utility.py','--fold',str(f),'--temps',*map(str,temps)],OUT/f'f{f}.log'):
            return
        results={t:json.loads((OUT/f't{t:.2f}_f{f}.json').read_text())['delta_mean'] for t in temps}
        if f==1:
            best=max(temps,key=lambda t:min(results[t],json.loads((OUT/f't{t:.2f}_f0.json').read_text())['delta_mean']))
            if min(results[best],json.loads((OUT/f't{best:.2f}_f0.json').read_text())['delta_mean'])<.5:
                break
            temps=[best]
        if f>=2 and min(results.values())<=0:
            break
    (OUT/'finished').touch()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int)
    p.add_argument('--temps',nargs='+',type=float)
    a=p.parse_args()
    if a.fold is None: supervise()
    else: run(a.fold,a.temps)
