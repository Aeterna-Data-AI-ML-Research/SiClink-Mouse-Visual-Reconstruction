"""Retrieve across the full glyph gallery by decoding identity and coarse ink maps."""
import json
import numpy as np
from scipy.linalg import solve
from scripts.exp63_task3_retrieval import (
    RUNS, load_paths, make_fold_splits, prepare_stimuli, corrected_utility,
    ExactPairOCFMemo, read_recording, time_bank, time_components, view,
    score_time, add_evidence, posterior, top, eval_ocf_closed_bank,
    paired_sample_bootstrap_z,
)

OUT = RUNS / 'exp66_visual_retrieval'


def neural_features(raw):
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], axis=-1)
    return np.sqrt(counts + .375).reshape(*raw.shape[:2], -1).astype('f')


def retrieve(raw, session, ink):
    return retrieve_repeat([x[:, :3] for x in raw], raw[session][:, 3:4], session, ink)


def retrieve_repeat(train, trial, session, ink):
    sources = [neural_features(x) for x in train]
    query = neural_features(trial)[:, 0]
    gram = cross = None
    for i, source in enumerate(sources):
        mean = source.mean((0, 1))
        scale = np.maximum(source.std((0, 1)), .12)
        z = (source - mean) / scale
        flat = z.reshape(-1, z.shape[-1])
        weight = .6 if i == session else .2
        g = weight * (flat.T @ flat) / source.shape[1]
        c = weight * z.mean(1).T
        gram = g if gram is None else gram + g
        cross = c if cross is None else cross + c
        if i == session:
            q = (query - mean) / scale
    gram.flat[::len(gram)+1] += .4 * gram.diagonal().mean()
    identity = q @ solve(gram, cross, assume_a='pos')
    shape = (identity @ ink) @ ink.T
    return posterior(add_evidence(identity, shape, .5), .36)


def combine(base, other):
    rows = np.arange(len(base))[:, None]
    shortlist = top(base, 200)
    additions = top(other, 200)
    union = np.zeros(base.shape, dtype=bool)
    union[rows, shortlist] = True
    union[rows, additions] = True
    extra = np.where(union, other, 0)
    mixed = .80 * base + .20 * extra / extra.sum(1, keepdims=True)
    np.testing.assert_allclose(mixed.sum(1), 1, atol=1e-5)
    hit = lambda ix: (ix == rows).any(1)
    old, new = hit(top(base, 100)), hit(top(mixed, 100))
    inside = hit(shortlist)
    assert union[rows, top(mixed, 100)].all()
    return mixed, dict(old=old, new=new, inside=inside, retrieved=hit(additions),
                       recovered=new & ~inside, gained=new & ~old, lost=old & ~new)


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
    kernel, _ = prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u = np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy', mmap_mode='r')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z:
        utility = corrected_utility(u, dict(z))
    blocks = json.loads((root/'catalog.json').read_text())['blocks']
    memo = ExactPairOCFMemo(RUNS/'exp65_task3_top200'/f'pairs_f{f}.npz')
    memo.path = OUT/f'pairs_f{f}.npz'
    vectors = []
    for mouse in ('mice1','mice2'):
        raw = [read_recording(root, next(e for e in blocks if e['split']=='train' and
               (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train = [x[:,:3] for x in raw]
        profiles = [x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit, days = zip(*(time_bank(x,p) for x,p in zip(train,profiles)))
        filters = time_components(days,'t3')
        control, pred, metrics = [], [], []
        for j,x in enumerate(raw):
            q,y = time_bank(x[:,3:4],profiles[j])
            base = posterior(add_evidence(view(fit,q,kernel,j)[2],
                             score_time(days,filters,y,kernel,j),.35),.36)
            mixed, hits = combine(base,retrieve(raw,j,ink))
            metrics.append(hits)
            control.extend(ids[np.argmax(base @ utility.T,axis=1)])
            pred.extend(ids[np.argmax(mixed @ utility.T,axis=1)])
        with np.load(RUNS/'exp50_reliable_time'/f't3_0.35_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(control,z['pred'])
            truth, baseline = z['truth'],z['scores']
        np.testing.assert_array_equal(truth,np.tile(ids,3))
        score = eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=6)
        assert len(score)==7224
        v = {k:np.concatenate([h[k] for h in metrics]) for k in metrics[0]}
        v.update(score=score,baseline=baseline)
        np.savez_compressed(OUT/f'f{f}_{mouse}.npz', **v, truth=truth,pred=pred)
        vectors.append(v)
        print(f,mouse,flush=True)
    allrows = {k:np.concatenate([v[k] for v in vectors]) for k in vectors[0]}
    report = {k:float(v.mean()) for k,v in allrows.items()}
    for a,b,scale in [('new','old',100),('score','baseline',1)]:
        group = lambda k: allrows[k].reshape(6,n).mean(0)*scale
        report[a+'_delta'] = paired_sample_bootstrap_z(group(a),group(b),seed=66+f)
    (OUT/f'f{f}.json').write_text(json.dumps(report,indent=2))
    print(f,report,flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    demo = load_block(load_paths().demo/'train/mice1/session1.npz',134,[(i,i+1) for i in range(25)])
    sample = np.resize(demo['X'],(210,4,134,25))
    ink = np.random.default_rng(66).normal(size=(210,16)).astype('f')
    prob = retrieve([sample]*3,0,ink)
    combine(prob,prob)
    for fold in (0,1):
        run(fold)
