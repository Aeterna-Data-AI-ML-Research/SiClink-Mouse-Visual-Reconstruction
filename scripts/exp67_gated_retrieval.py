"""Selective outside-gallery promotion on low-confidence Task 3 trials."""
import json
import numpy as np
from scripts.exp66_visual_retrieval import retrieve
from scripts.exp63_task3_retrieval import (
    RUNS, load_paths, make_fold_splits, prepare_stimuli, corrected_utility,
    ExactPairOCFMemo, read_recording, time_bank, time_components, view,
    score_time, add_evidence, posterior, top, eval_ocf_closed_bank,
    paired_sample_bootstrap_z,
)

OUT = RUNS / 'exp67_gated_retrieval'
WEIGHTS = (.01,.03,.05,.10)


def gated_inputs(base, other):
    rows = np.arange(len(base))[:,None]
    prior = top(base,200)
    first = top(base,100)
    # Bottom confidence quartile by total probability on the decoder's top 100.
    mass = base[rows,first].sum(1)
    active = np.argsort(mass,kind="stable")[:len(base)//4]
    outsiders = np.zeros_like(base)
    nominations = top(other,200)
    outsiders[rows,nominations] = other[rows,nominations]
    outsiders[rows,prior] = 0
    outsiders = outsiders[active]
    norm = outsiders.sum(1,keepdims=True)
    outsiders = np.divide(outsiders,norm,out=base[active].copy(),where=norm>0)
    return active, outsiders, (first==rows).any(1), (prior==rows).any(1)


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
    memo = ExactPairOCFMemo(RUNS/'exp66_visual_retrieval'/f'pairs_f{f}.npz')
    memo.path = OUT/f'pairs_f{f}.npz'
    vectors = {w: [] for w in WEIGHTS}
    for mouse in ('mice1','mice2'):
        raw = [read_recording(root, next(e for e in blocks if e['split']=='train' and
               (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        train = [x[:,:3] for x in raw]
        profiles = [x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit, days = zip(*(time_bank(x,p) for x,p in zip(train,profiles)))
        filters = time_components(days,'t3')
        control = []
        records = {w: [] for w in WEIGHTS}
        for j,x in enumerate(raw):
            q,y = time_bank(x[:,3:4],profiles[j])
            base = posterior(add_evidence(view(fit,q,kernel,j)[2],
                             score_time(days,filters,y,kernel,j),.35),.36)
            decisions = ids[np.argmax(base @ utility.T,axis=1)]
            control.extend(decisions)
            active, outsiders, old, inside = gated_inputs(base,retrieve(raw,j,ink))
            for w in WEIGHTS:
                mixed = (1-w)*base[active]+w*outsiders
                np.testing.assert_allclose(mixed.sum(1),1,atol=1e-5)
                hit = old.copy()
                hit[active] = (top(mixed,100)==active[:,None]).any(1)
                pred = decisions.copy()
                pred[active] = ids[np.argmax(mixed @ utility.T,axis=1)]
                records[w].append((pred,hit,old,hit & ~inside))
        with np.load(RUNS/'exp50_reliable_time'/f't3_0.35_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(control,z['pred'])
            truth, baseline = z['truth'], z['scores']
        np.testing.assert_array_equal(truth,np.tile(ids,3))
        results = [np.concatenate(records[w],axis=1) for w in WEIGHTS]
        scores = eval_ocf_closed_bank(np.concatenate([r[0] for r in results]),
                    np.tile(truth,len(results)),pix,memo,n_workers=6).reshape(len(results),7224)
        saved = dict(truth=truth,baseline=baseline)
        for w,(pred,hit,old,recovered),score in zip(WEIGHTS,results,scores):
            vectors[w].append((score,baseline,hit,old,recovered))
            saved[f'arm_{w}'] = np.stack((pred,score,hit,old,recovered))
        np.savez_compressed(OUT/f'f{f}_{mouse}.npz',**saved)
        print(f,mouse,flush=True)
    report = {}
    for w,blocks in vectors.items():
        score,baseline,hit,old,recovered = np.concatenate(blocks,axis=1)
        assert len(score)==14448
        record = dict(recovered=int(recovered.sum()),gained=int((hit>old).sum()),
                      lost=int((hit<old).sum()))
        for name,a,b in [('ocf',score,baseline),('recall',100*hit,100*old)]:
            record[name] = dict(base=b.mean(),candidate=a.mean(),
                **paired_sample_bootstrap_z(a.reshape(6,n).mean(0),b.reshape(6,n).mean(0),seed=67+f))
        report[w] = record
    (OUT/f'f{f}.json').write_text(json.dumps(report,indent=2))
    print('Finished fold',f,flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    demo = load_block(load_paths().demo/'train/mice1/session1.npz',134,[(i,i+1) for i in range(25)])
    sample = np.resize(demo['X'],(210,4,134,25))
    ink = np.random.default_rng(67).normal(size=(210,16)).astype('f')
    p = retrieve([sample]*3,0,ink)
    active, outsiders, _, _ = gated_inputs(p,np.roll(p,7,axis=1))
    np.testing.assert_allclose(outsiders.sum(1),1,atol=1e-5)
    assert len(active)==52
    for fold in (0,1):
        run(fold)
