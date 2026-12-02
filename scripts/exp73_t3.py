"""Nested pairwise contrast and capacity-matched reliability selection experiments."""
import sys
import json
import numpy as np
import torch
from scripts.exp72_within_window_timing import timing_features
from scripts.exp70_union_reranker import (RUNS,load_paths,make_fold_splits,prepare_stimuli,
    corrected_utility,ExactPairOCFMemo,read_recording,episodes,train_model,ranker,
    neural_features,posterior,top,rescore,eval_ocf_closed_bank,paired_sample_bootstrap_z)

OUT=RUNS/'exp73_evidence_ladder'


def contrast(x,ix,base,q,g,train):
    # Learn neuron/window noise and repeat reliability only from gallery repeats.
    reliability=[]
    for raw in train:
        z=neural_features(raw)
        noise=z.var(axis=1,ddof=1).mean(0)
        signal=np.maximum(z.mean(1).var(0)-noise/z.shape[1],0)
        reliability.append(signal/(signal+noise+.001))
    weight=np.mean(reliability,0)
    leaders=np.argsort(-base,axis=1)[:,:4]
    out=np.empty((*ix.shape,2),dtype='f')
    for start in range(0,len(q),12):
        sl=slice(start,start+12)
        candidate=g[ix[sl]]
        margins=[]
        for j in range(4):
            rival=g[leaders[sl,j]][:,None,:]
            diff=candidate-rival
            w=weight*np.minimum(abs(diff),3)
            vote=((q[sl,None,:]-.5*(candidate+rival))*diff*w).sum(-1)
            margins.append(vote/np.maximum(np.sqrt((w*diff**2).sum(-1)),.01))
        out[sl]=np.stack([np.mean(margins,0),np.min(margins,0)],axis=-1)
    return np.concatenate([x,out],axis=-1)


def feature_selector(train):
    reliability=[]
    for raw in train:
        z=timing_features(raw)
        noise=z.var(1,ddof=1).mean(0)
        signal=z.mean(1).var(0)-noise/z.shape[1]
        reliability.append(signal/(noise+.01))
    rel=np.mean(reliability,0)
    width=len(rel)//2
    matched=width+np.arange(width).reshape(-1,width//4).T.ravel()
    indices=np.where(rel[matched]>rel[:width],matched,np.arange(width))
    return lambda raw: timing_features(raw)[...,indices]


def run(f,arm):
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
    cache=RUNS/'exp70_union_reranker'/f'pairs_f{f}.npz'
    memo = ExactPairOCFMemo(cache if cache.exists() else RUNS/'exp50_reliable_time'/'pairs.npz')
    memo.path = OUT/f'pairs_f{f}.npz'
    vectors = []
    for mouse in ('mice1','mice2'):
        raw = [read_recording(root, next(e for e in blocks if e['split']=='train' and
               (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train = [x[:,:3] for x in raw]
        seed = 690+f*2+int(mouse[-1])
        features = feature_selector(train) if arm=="selection" else neural_features
        extra = contrast if arm=="pairwise" else None
        model = ranker(train,kernel,ink,seed+1000,features,extra,feature_selector if arm=="selection" else None)
        net,_ = train_model(train,kernel,ink,seed,features)
        records = []
        for q,g,base in episodes(train,[x[:,3:4] for x in raw],kernel,features):
            with torch.no_grad():
                other = posterior(net(q,g,ink).numpy(),.36)
            revised,blend = rescore(model,base,other,q.numpy(),g.numpy(),extra,train)
            hit=(top(revised,100)==np.arange(n)[:,None]).any(1)
            records.append((ids[np.argmax(revised@utility.T,axis=1)],hit))
        pred,hit=map(np.concatenate,zip(*records))
        archive=RUNS/'exp70_union_reranker'/f'f{f}_{mouse}.npz'
        if archive.exists():
            with np.load(archive) as z:
                truth,old,baseline=z['truth'],z['new'],z['score']
        else:
            control_model=ranker(train,kernel,ink,seed+1000)
            control_net=net if arm=='pairwise' else train_model(train,kernel,ink,seed)[0]
            rows=[]
            for q,g,base in episodes(train,[x[:,3:4] for x in raw],kernel):
                with torch.no_grad():
                    other=posterior(control_net(q,g,ink).numpy(),.36)
                p,_=rescore(control_model,base,other,q.numpy(),g.numpy())
                rows.append((ids[(p@utility.T).argmax(1)],(top(p,100)==np.arange(n)[:,None]).any(1)))
            oldpred,old=map(np.concatenate,zip(*rows))
            truth=np.tile(ids,3)
            baseline=eval_ocf_closed_bank(oldpred,truth,pix,memo,n_workers=6)
        np.testing.assert_array_equal(truth,np.tile(ids,3))
        score=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
        assert len(score)==7224
        vectors.append((score,baseline,hit,old))
        np.savez_compressed(OUT/f'{arm}_f{f}_{mouse}.npz',score=score,baseline=baseline,hit=hit,old=old,pred=pred,truth=truth)
        print('Scored',f,mouse,flush=True)
    score,baseline,hit,old=np.concatenate(vectors,axis=1)
    report={}
    for name,a,b in [('ocf',score,baseline),('recall',100*hit,100*old)]:
        a,b=[v.reshape(6,n).mean(0) for v in (a,b)]
        report[name]=dict(candidate=float(a.mean()),control=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=72+f))
    (OUT/f'{arm}_f{f}.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)



if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    torch.set_num_threads(4)
    demo=load_block(load_paths().demo/'train/mice1/session1.npz',134,[(i,i+1) for i in range(25)])
    raw=np.resize(demo['X'],(20,3,134,25))
    assert feature_selector([raw])(raw).shape==neural_features(raw).shape
    z=neural_features(raw)[:,0]
    assert contrast(np.zeros((20,2,1)),np.tile([0,1],(20,1)),np.eye(20),z,z,[raw]).shape==(20,2,3)
    for fold in map(int,sys.argv[2:]):
        run(fold,sys.argv[1])
