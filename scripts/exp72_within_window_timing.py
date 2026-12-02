"""Learn within-window temporal evidence with nested repeat supervision."""
import json
import numpy as np
import torch
from scripts.exp70_union_reranker import (RUNS,load_paths,make_fold_splits,prepare_stimuli,
    corrected_utility,ExactPairOCFMemo,read_recording,episodes,train_model,ranker,
    neural_features,posterior,top,rescore,eval_ocf_closed_bank,paired_sample_bootstrap_z)

OUT=RUNS/'exp72_within_window_timing'


def timing_features(raw):
    contrasts=[]
    for a,b in [(3,7),(7,11),(11,16),(16,23)]:
        counts=raw[...,a:b]
        ramp=np.linspace(-1,1,b-a,dtype='f')
        contrast=(counts@ramp)/np.sqrt(1+counts.sum(-1))
        contrasts.append(contrast.reshape(*raw.shape[:2],-1))
    return np.concatenate([neural_features(raw),*contrasts],axis=-1).astype('f')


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
    memo = ExactPairOCFMemo(RUNS/'exp70_union_reranker'/f'pairs_f{f}.npz')
    memo.path = OUT/f'pairs_f{f}.npz'
    vectors = []
    for mouse in ('mice1','mice2'):
        raw = [read_recording(root, next(e for e in blocks if e['split']=='train' and
               (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train = [x[:,:3] for x in raw]
        seed = 690+f*2+int(mouse[-1])
        model = ranker(train,kernel,ink,seed+1000,timing_features)
        net,_ = train_model(train,kernel,ink,seed,timing_features)
        records = []
        for q,g,base in episodes(train,[x[:,3:4] for x in raw],kernel,timing_features):
            with torch.no_grad():
                other = posterior(net(q,g,ink).numpy(),.36)
            revised,blend = rescore(model,base,other,q.numpy(),g.numpy())
            hit=(top(revised,100)==np.arange(n)[:,None]).any(1)
            records.append((ids[np.argmax(revised@utility.T,axis=1)],hit))
        pred,hit=map(np.concatenate,zip(*records))
        with np.load(RUNS/'exp70_union_reranker'/f'f{f}_{mouse}.npz') as z:
            truth,old,baseline=z['truth'],z['new'],z['score']
        np.testing.assert_array_equal(truth,np.tile(ids,3))
        score=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
        assert len(score)==7224
        vectors.append((score,baseline,hit,old))
        np.savez_compressed(OUT/f'f{f}_{mouse}.npz',score=score,baseline=baseline,hit=hit,old=old,pred=pred,truth=truth)
        print('Scored',f,mouse,flush=True)
    score,baseline,hit,old=np.concatenate(vectors,axis=1)
    report={}
    for name,a,b in [('ocf',score,baseline),('recall',100*hit,100*old)]:
        a,b=[v.reshape(6,n).mean(0) for v in (a,b)]
        report[name]=dict(candidate=float(a.mean()),control=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=72+f))
    (OUT/f'f{f}.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    torch.set_num_threads(4)
    demo=load_block(load_paths().demo/'train/mice1/session1.npz',134,[(i,i+1) for i in range(25)])
    raw=demo['X'].reshape(-1,1,134,25)
    feat=timing_features(raw)
    assert feat.shape[-1]==8*134 and np.isfinite(feat).all()
    for fold in (0,1):
        run(fold)
