"""Paired full-fold decision ablations on the frozen exp70 retrieval recipe."""
import json
import numpy as np
import torch
from sklearn.utils.extmath import randomized_svd
from scripts.exp70_union_reranker import (RUNS,load_paths,make_fold_splits,prepare_stimuli,
    corrected_utility,ExactPairOCFMemo,read_recording,episodes,ranker,train_model,posterior,
    rescore,top,eval_ocf_closed_bank,paired_sample_bootstrap_z)
OUT = RUNS/'exp71_decision_research'


def norm(x):
    return x/x.sum(axis=1,keepdims=True)


def decisions(p,base,other,u,raw,low,ink):
    expected = p@u.T
    yield 'control',expected
    yield 'cooling',norm(p**1.10)@u.T
    balanced = p.copy()
    for _ in range(12):
        balanced = norm(balanced/balanced.sum(0))
    yield 'sinkhorn',balanced@u.T
    sparse = p.copy()
    ordered = np.argsort(-p,axis=1)
    mass = np.take_along_axis(p,ordered,axis=1).cumsum(1)
    sparse[np.arange(len(p))[:,None],ordered] *= (mass-np.take_along_axis(p,ordered,axis=1))<.95
    yield 'nucleus',norm(sparse)@u.T
    yield 'low_rank_utility',.8*expected+.2*(p@low.T)
    yield 'utility_shrinkage',.75*expected+.25*(p@raw.T)
    sd = np.sqrt(np.maximum(p@(u*u).T-expected**2,0))
    yield 'risk_penalty',expected-.08*sd
    yield 'action_bias',expected-.1*u.mean(1)[None,:]
    affinity=np.sqrt(base*other).sum(1)
    yield 'adaptive_temperature',norm(p**(1+.15*(affinity>np.median(affinity))[:,None]))@u.T
    ranks=[np.argsort(np.argsort(-v,axis=1),axis=1) for v in (base,other)]
    rrf=norm(1/(60.+ranks[0])+1/(60.+ranks[1])).astype('f')
    yield 'rank_fusion',.95*expected+.05*(rrf@u.T)
    # Softly condition support on the most likely ink-density quartile.
    groups=np.searchsorted(np.quantile(ink,[.25,.5,.75]),ink)
    group_mass=p@np.eye(4,dtype='f')[groups]
    yield 'ink_conditioning',norm(p*(.8+.8*group_mass[:,groups]))@u.T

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
    left,sing,right=randomized_svd(utility,n_components=64,random_state=71)
    low=(left*sing)@right
    density=pix[ids].mean((1,2))
    memo = ExactPairOCFMemo(RUNS/'exp70_union_reranker'/f'pairs_f{f}.npz')
    memo.path = OUT/f'pairs_f{f}.npz'
    vectors = []
    for mouse in ('mice1','mice2'):
        raw = [read_recording(root, next(e for e in blocks if e['split']=='train' and
               (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train = [x[:,:3] for x in raw]
        seed = 690+f*2+int(mouse[-1])
        model = ranker(train,kernel,ink,seed+1000)
        net,_ = train_model(train,kernel,ink,seed)
        records = {}
        for q,g,base in episodes(train,[x[:,3:4] for x in raw],kernel):
            with torch.no_grad():
                other = posterior(net(q,g,ink).numpy(),.36)
            revised,blend = rescore(model,base,other,q.numpy(),g.numpy())
            for name,actions in decisions(revised,base,other,utility,u,low,density):
                records.setdefault(name,[]).extend(ids[actions.argmax(1)])
        with np.load(RUNS/'exp70_union_reranker'/f'f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(records['control'],z['pred'])
            truth=z['truth']
            scores={'control':z['score']}
        for name,outputs in records.items():
            if name!='control':
                scores[name]=eval_ocf_closed_bank(outputs,truth,pix,memo,n_workers=6)
        assert all(len(v)==7224 for v in scores.values())
        np.savez_compressed(OUT/f'f{f}_{mouse}.npz',**scores)
        vectors.append(scores)
        print('scored',f,mouse,flush=True)
    means={k:np.concatenate([v[k] for v in vectors]).reshape(6,n).mean(0) for k in scores}
    result={k:dict(ocf=float(v.mean()),**paired_sample_bootstrap_z(v,means['control'],seed=71+f))
            for k,v in means.items()}
    (OUT/f'f{f}.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    torch.set_num_threads(4)
    demo=load_block(load_paths().demo/'train/mice1/session1.npz',134)
    x=demo['X'][:32].astype('f')
    p=norm(1+np.abs(x@x.T))
    for _,scores in decisions(p,p,p,p,p,p,x.mean(1)):
        assert np.isfinite(scores).all()
    for f in (0,1):
        run(f)
