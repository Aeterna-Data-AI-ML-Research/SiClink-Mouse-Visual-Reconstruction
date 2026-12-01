"""Exact Task 1 sensitivity to repeat count, including a labeled multi-day stress test."""
import json
import sys
import numpy as np
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import read_recording,refine_unseen,latency_features
from scripts.exp32_task1_agreement import estimates
from scripts.exp39_spatial_gaussian import make_kernel,rich_features,spatial_operators,SpatialEvidence
from scripts.exp40_portable import pair_utility_matrix
from scripts.exp40_transfer import counts
from scripts.supervise_exp32 import RUNS,launch
from siclink.exp28_krr_assign.features import assign
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp53_repeat_curve'
def standardized(l):
    y=l-l.mean(1,keepdims=True)
    y-=y.mean(0)
    return y/max(np.median(y.std(1)),1e-8)

def grouped(mats,orders,groups):
    # Each row is a stimulus repeated across recordings. Its label is hidden from
    # decoding. The experimenter aligns independent recordings by presented stimulus.
    reorder=np.argsort(orders,axis=1)
    return [sum(standardized(mats[d])[reorder[d]] for d in group) for group in groups]

def run(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    folds=make_fold_splits(img,seed=0)
    pool=np.setdiff1d(np.arange(len(img)),np.concatenate([s.unseen_targets for s in folds]))
    u=np.random.default_rng(3205).permutation(pool)[680+340*(f-4):680+340*(f-3)]
    ids=np.setdiff1d(np.arange(len(img)),u)
    assert (len(u),len(ids))==(340,2408)
    with np.load(RUNS/'exp44_unseen_utility'/f'forest_f{f}.npz') as z: util=pair_utility_matrix(pix[u],dict(z))
    bank=pix.astype('f')/255
    kernel=make_kernel(rich_features(bank),ids,u);ops=spatial_operators(bank,ids,u,kernel)
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp44_unseen_utility'/'exact_pairs.npz')
    memo.path=OUT/'pairs.npz'
    if memo.path.exists():memo.load()
    results={}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in entries if e['split']=='train' and (e['mouse'],e['session'])==(mouse,f'session{i}')))[0] for i in range(1,5)]
        fit=[x[ids] for x in raw]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in fit]
        aligned=[latency_features(x,p) for x,p in zip(fit,profiles)]
        unaligned=[counts(x) for x in fit]
        rates,w,_=estimates(aligned,kernel,None)
        r0,w0,_=estimates(unaligned,kernel,None)
        model=SpatialEvidence(aligned,kernel,ops)
        order=np.stack([np.random.default_rng(3200+100*f+10*mi+i).permutation(340) for i in range(4)])
        truth=u[order]
        allq=[x[t] for x,t in zip(raw,truth)]
        for nr in (1,2,4):
            q=[latency_features(x[:,:nr],p) for x,p in zip(allq,profiles)]
            oq=[counts(x[:,:nr]).sum(1) for x in allq]
            aux=[model.score(x,i,w[i],True) for i,x in enumerate(q)]
            _,ls=refine_unseen([x.sum(1) for x in q],rates,w,aux,nr,True)
            hard,bs=refine_unseen(oq,r0,w0,[np.zeros_like(x) for x in aux],nr,True)
            def evaluate(key,new,old,target):
                pred=np.concatenate(new);base=np.concatenate(old);y=np.ravel(target)
                a=eval_ocf_closed_bank(u[pred],y,pix,memo,n_workers=4)
                b=eval_ocf_closed_bank(u[base],y,pix,memo,n_workers=4)
                results.setdefault(key,[]).append((float(a.mean()),float(b.mean())))
            chosen=[np.argmax(posterior(x,.22)@util.T,axis=1) for x in ls]
            evaluate(f'within_{nr}',chosen,hard,truth)
            if nr==4:
                with np.load(RUNS/'exp44_unseen_utility'/f't0.22_f{f}_{mouse}.npz') as z:
                    np.testing.assert_array_equal(u[np.concatenate(chosen)],z['pred'])
                for groups in ([[0,1],[2,3]],[[0,1,2,3]]):
                    n=4*len(groups[0])
                    logit=grouped(ls,order,groups)
                    bl=grouped(bs,order,groups)
                    chosen=[np.argmax(posterior(x,.22)@util.T,axis=1) for x in logit]
                    evaluate(f'across_days_{n}',chosen,[assign(x) for x in bl],np.tile(u,len(groups)))
    summary={}
    for name,rows in results.items():
        a,b=np.mean(rows,axis=0)
        summary[name]=dict(candidate=a,baseline=b,delta=a-b)
    (OUT/f'f{f}.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)>1:run(int(sys.argv[1]))
    else:
        (OUT/'NOTES.md').write_text('Measure the 39.449 and promoted Task 1 methods with 1, 2 and 4 real within-session repeats on both full fresh groups of 340 characters. Also construct a distinct across-session stress test by aligning evidence for the same presentations after each method decodes independently permuted blocks. Pool 8 or 16 genuine trials across 2 or 4 sessions. No target labels enter the decoder or any choice of hyperparameter. Across-day evidence has a different noise distribution from 20 same-session test repeats and is not an estimate of public OCF. All processing and data are local.\n')
        for f in (4,5):
            if not launch(['scripts/exp53_repeat_curve.py',str(f)],OUT/f'f{f}.log'):break
        else:(OUT/'finished').touch()
