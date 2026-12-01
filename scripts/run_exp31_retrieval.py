"""Full canonical folds for Task 2 pair reranking and Task 3 repeat retrieval."""
import argparse
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts.run_exp29_gain39_timing import gain_ll, load_train, rich_kernel, timing_term
from siclink.exp28_krr_assign.features import assign, krr, reliability
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def standardized(matrix):
    return (matrix - matrix.mean(1, keepdims=True)) / np.maximum(matrix.std(1, keepdims=True), 1e-7)


def shortlist(matrix, size):
    return np.argpartition(-matrix, size-1, axis=1)[:, :size]


def pairs(fit, observed, kernel, size=100):
    means = np.array([s.mean(1) for s in fit])
    mean = means.mean(0)
    w = reliability(mean, np.mean([s[:,0] for s in fit],axis=0), kernel)
    rate = .75*krr(mean,kernel)[0]+.25*mean
    count = observed.sum(1)
    rate *= np.clip((count.mean(0)/observed.shape[1]+.001)/(rate.mean(0)+.001),.25,4)
    base = gain_ll(count,rate,w)
    idx = shortlist(base,size)
    def gather(matrix):
        return np.take_along_axis(standardized(matrix),idx,axis=1)
    per_trial = np.stack([gather(gain_ll(obs,rate,w)) for obs in observed.transpose(1,0,2)])
    centered = means - means.mean(1,keepdims=True)
    consistent = np.maximum(centered.mean(0).var(0) - centered.var(0).mean(0)/len(fit),0)
    stable = consistent/(consistent+centered.var(0).mean(0)+1e-6)
    features = [gather(base),gather(timing_term(count,rate,w)),gather(gain_ll(count,rate,w*stable)),
                per_trial.min(0),per_trial.max(0),per_trial.std(0)]
    return base,idx,np.stack(features,axis=-1).astype('f')


def rerank(fit, observed, kernel,size=100):
    features,labels = [],[]
    for i in range(len(fit)):
        _,indices,x = pairs(fit[:i]+fit[i+1:],fit[i],kernel,size)
        features.append(x.reshape(-1,x.shape[-1]))
        labels.append((indices==np.arange(len(indices))[:,None]).ravel())
    model = HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=15,min_samples_leaf=80,
                                           l2_regularization=2,early_stopping=False,random_state=31)
    model.fit(np.concatenate(features),np.concatenate(labels))
    base,idx,x = pairs(fit,observed,kernel,size)
    learned = model.decision_function(x.reshape(-1,x.shape[-1])).reshape(idx.shape)
    values = np.take_along_axis(base,idx,axis=1)
    # Keep each row's score distribution and retain assignment fallback outside top 100.
    fused = standardized(values)+standardized(learned)
    ordered = np.take_along_axis(idx,np.argsort(fused,axis=1),axis=1)
    candidate = base.copy()
    np.put_along_axis(candidate,ordered,np.sort(values,axis=1),axis=1)
    return base,candidate


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['t2','t3'])
    task=parser.parse_args().task
    paths=load_paths()
    out=paths.runs/f'exp31_{task}'
    out.mkdir(exist_ok=True)
    demo=next(iter(load_train(paths.demo).values()))['X']
    if task=='t2':
        # Exercise both fit and inference with repeated demo observations.
        rng=np.random.default_rng(31)
        bank=rng.uniform(size=(32,64,64)).astype('f')
        kern=rich_kernel(bank)
        idx=rng.integers(len(demo),size=(32,4))
        repeats=[demo[idx]+rng.poisson(.3,(32,4,demo.shape[1])) for _ in range(4)]
        assert np.isfinite(rerank(repeats[:3],repeats[3],kern,8)[1]).all()
    else:
        from scripts.exp31_repeat_model import smoke
        smoke(demo)
    print('demo passed',flush=True)
    blocks=load_train(paths.official)
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pixels=((pics>=128)*255).astype(np.uint8)
    previous='exp30_t2_noise_transfer' if task=='t2' else 'exp30_crossfit_noise'
    memo=ExactPairOCFMemo(paths.runs/previous/'exact_pairs.npz')
    memo.path=out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    for fold,split in enumerate(make_fold_splits(pics,seed=0)[:2]):
        ids=split.seen_targets
        assert len(ids)==2408 and len(split.unseen_targets)==340
        kernel=rich_kernel(pixels[ids].astype('f')/255)
        for mouse in ('mice1','mice2'):
            path=out/f'{mouse}_f{fold}.json'
            if path.exists():
                continue
            sessions=[]
            for s in [*split.train_sessions,split.heldout_session]:
                b=blocks[mouse,s]
                order=np.lexsort((b['ids'].astype(str),b['y']))
                assert np.array_equal(b['y'][order],np.repeat(np.arange(len(pics)),4))
                sessions.append(b['X'][order].reshape(len(pics),4,-1)[ids])
            fit=[x[:,:3] for x in sessions[:3]]
            assert sum(map(len,fit))==7224
            if task=='t2':
                base,cand=rerank(fit,sessions[-1],kernel)
                truth=ids
                arms=[ids[assign(s)] for s in (base,cand)]
                result={}
            else:
                from scripts.exp31_repeat_model import retrieve
                arms,result=retrieve(fit,[x[:,3] for x in sessions[:3]],kernel,ids)
                truth=np.tile(ids,3)
                assert len(truth)==7224
            scores=[eval_ocf_closed_bank(a,truth,pixels,memo,n_workers=6) for a in arms]
            result.update(n=len(truth),ocf=[float(s.mean(dtype='d')) for s in scores],
                          paired=paired_sample_bootstrap_z(scores[1],scores[0],seed=42))
            reference=json.loads((paths.runs/previous/path.name).read_text())['ocf'][0]
            assert abs(reference-result['ocf'][0])<1e-5
            path.write_text(json.dumps(result,indent=2))
            print(mouse,fold,result,flush=True)


if __name__=='__main__':
    main()
