"""Nested repeat-held-out reranking of both retrievers' top-200 lists."""
import json
import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scripts.exp69_contrastive_retrieval import (
    RUNS,load_paths,make_fold_splits,prepare_stimuli,corrected_utility,
    ExactPairOCFMemo,read_recording,episodes,train_model,fit_bank,
    neural_features,posterior,top,eval_ocf_closed_bank,paired_sample_bootstrap_z,
)


OUT = RUNS/'exp70_union_reranker'


def normalized(x):
    return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def inner_net(train,ink,seed,features_fn=neural_features,*,epochs=6,on_epoch=None):
    # Two source repeats remain. Mine negatives by neural-template similarity
    # because the decoder covariance estimator requires at least two gallery repeats.
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    z = [features_fn(x) for x in train]
    bank = []
    repeats = train[0].shape[1]
    for hold in range(repeats):
        gallery = [np.delete(x,hold,axis=1).mean(1) for x in z]
        means = [g.mean(0) for g in gallery]
        scales = [np.maximum(g.std(0),.12) for g in gallery]
        gallery = [(g-m)/s for g,m,s in zip(gallery,means,scales)]
        shared = np.mean(gallery,axis=0)
        for j,x in enumerate(z):
            q = (x[:,hold]-means[j])/scales[j]
            g = .5*gallery[j]+.5*shared
            similarity = normalized(q) @ normalized(g).T
            missed = ~(top(similarity,200)==np.arange(len(q))[:,None]).any(1)
            bank.append((torch.from_numpy(q),torch.from_numpy(g),missed,top(similarity,12)))
    return fit_bank(bank,ink,rng,epochs=epochs,on_epoch=on_epoch)[0]


def design(base,other,q,g):
    rows = np.arange(len(base))[:,None]
    ix = np.concatenate([top(base,200),top(other,200)],axis=1)
    in_base = np.zeros_like(base,dtype=bool)
    in_base[rows,ix[:,:200]] = True
    valid = np.ones_like(ix,dtype=bool)
    valid[:,200:] = ~in_base[rows,ix[:,200:]]
    a,b = [np.log(np.maximum(p[rows,ix],1e-30)) for p in (base,other)]
    def log_rank(p):
        return np.log1p(np.argsort(np.argsort(-p,axis=1),axis=1)[rows,ix])
    cosine = (normalized(q) @ normalized(g).T)[rows,ix]
    agreement = np.sqrt(base*other).sum(1,keepdims=True)
    gap = b-a
    x = np.stack([a,b,log_rank(base),log_rank(other),gap**2,cosine,
                  gap*agreement,gap*np.log(base.max(1,keepdims=True)),
                  gap*np.log(other.max(1,keepdims=True))],axis=-1)
    return ix,valid,x


def ranker(train,kernel,ink,seed,features_fn=neural_features,extra_design=None,feature_factory=None):
    rng = np.random.default_rng(seed)
    features,labels = [],[]
    for hold in range(train[0].shape[1]):
        sources = [np.delete(x,hold,axis=1) for x in train]
        inner_features = feature_factory(sources) if feature_factory else features_fn
        net = inner_net(sources,ink,seed+hold,inner_features)
        for q,g,base in episodes(sources,[x[:,hold:hold+1] for x in train],kernel,inner_features):
            with torch.no_grad():
                other = posterior(net(q,g,ink).numpy(),.36)
            ix,valid,x = design(base,other,q.numpy(),g.numpy())
            if extra_design is not None:
                x = extra_design(x,ix,base,q.numpy(),g.numpy(),sources)
            y = ix==np.arange(len(ix))[:,None]
            keep = valid & (y | (rng.random(y.shape)<.07))
            features.append(x[keep])
            labels.append(y[keep])
    model = make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=350))
    model.fit(np.concatenate(features),np.concatenate(labels))
    return model


def rescore(model,base,other,q,g,extra_design=None,train=None):
    blend = softmax(.85*np.log(np.maximum(base,1e-30))+.15*np.log(np.maximum(other,1e-30)),axis=1)
    ix,valid,x = design(base,other,q,g)
    if extra_design is not None:
        x = extra_design(x,ix,base,q,g,train)
    rows,cols = np.nonzero(valid)
    logit = np.full(ix.shape,-np.inf)
    logit[valid] = model.decision_function(x[valid])
    original = blend[rows,ix[rows,cols]]
    mass = np.where(valid,blend[np.arange(len(ix))[:,None],ix],0).sum(1)
    probs = softmax(logit,axis=1)[valid]*mass[rows]
    revised = blend.copy()
    revised[rows,ix[rows,cols]] = .5*original+.5*probs
    np.testing.assert_allclose(revised.sum(1),1,atol=2e-6)
    return revised,blend


def run(f):
    root = load_paths().official
    img = np.load(root/'train/pictures.npz')['images']
    pix = ((img >= 128)*255).astype('B')
    sp = make_fold_splits(img, seed=0)[f]
    ids = sp.seen_targets
    n = len(ids)
    assert (len(sp.unseen_targets), n, 3*n) == (340, 2408, 7224)
    ink = pix[ids].reshape(n,16,4,16,4).mean((2,4)).reshape(n,-1).astype('f')
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink,axis=1,keepdims=True), 1e-8)
    ink = torch.from_numpy(ink*16)
    kernel, _ = prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u = np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy', mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z:
        utility = corrected_utility(u, dict(z))
    blocks = json.loads((root/'catalog.json').read_text())['blocks']
    memo = ExactPairOCFMemo(RUNS/'exp69_contrastive_retrieval'/f'pairs_f{f}.npz')
    memo.path = OUT/f'pairs_f{f}.npz'
    vectors = []
    for mouse in ('mice1','mice2'):
        raw = [read_recording(root, next(e for e in blocks if e['split']=='train' and
               (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train = [x[:,:3] for x in raw]
        seed = 690+f*2+int(mouse[-1])
        model = ranker(train,kernel,ink,seed+1000)
        net,_ = train_model(train,kernel,ink,seed)
        records = []
        for q,g,base in episodes(train,[x[:,3:4] for x in raw],kernel):
            with torch.no_grad():
                other = posterior(net(q,g,ink).numpy(),.36)
            revised,blend = rescore(model,base,other,q.numpy(),g.numpy())
            def hit(p,k):
                return (top(p,k)==np.arange(n)[:,None]).any(1)
            records.append((ids[np.argmax(revised @ utility.T,axis=1)],ids[np.argmax(blend @ utility.T,axis=1)],
                            hit(revised,100),hit(blend,100),hit(base,100),~hit(base,200)))
        pred,control,new,blendhit,old,outside = map(np.concatenate,zip(*records))
        with np.load(RUNS/'exp69_contrastive_retrieval'/f'f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(control,z['pred'])
            np.testing.assert_array_equal(blendhit,z['new'])
            np.testing.assert_array_equal(old,z['old'])
            truth,baseline,blendscore = z['truth'],z['baseline'],z['scores']
        np.testing.assert_array_equal(truth,np.tile(ids,3))
        score = eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
        assert len(score)==7224
        records = dict(score=score,baseline=baseline,blendscore=blendscore,new=new,
                       blendhit=blendhit,old=old,outside=outside)
        np.savez_compressed(OUT/f'f{f}_{mouse}.npz',**records,pred=pred,truth=truth)
        vectors.append(records)
        print(f,mouse,flush=True)
    v = {k:np.concatenate([m[k] for m in vectors]) for k in records}
    report = dict(outside_hits={k:int((v[k]&v['outside']).sum()) for k in ('new','blendhit','old')})
    for key,k,ref,scale in [('recall_vs_blend','new','blendhit',100),('recall_vs_base','new','old',100),
                            ('ocf_vs_blend','score','blendscore',1),('ocf_vs_base','score','baseline',1)]:
        a,b = v[k].reshape(6,n).mean(0)*scale,v[ref].reshape(6,n).mean(0)*scale
        report[key] = dict(control=float(b.mean()),candidate=float(a.mean()),
                           **paired_sample_bootstrap_z(a,b,seed=70+f))
    (OUT/f'f{f}.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    torch.set_num_threads(4)
    demo = load_block(load_paths().demo/'train/mice1/session1.npz',134,[(i,i+1) for i in range(25)])
    z = neural_features(np.resize(demo['X'],(240,2,134,25)))
    q,g = normalized(z[:,0]),normalized(z[:,1])
    p = softmax(q@g.T,axis=1)
    ix,valid,x = design(p,np.roll(p,1,axis=1),q,g)
    m = LogisticRegression().fit(x[valid],(ix==np.arange(len(p))[:,None])[valid])
    rescore(m,p,np.roll(p,1,axis=1),q,g)
    for fold in (0,1):
        run(fold)
