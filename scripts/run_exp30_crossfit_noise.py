"""Test cross-fitted noise variances against both saved Exp29 controls."""
import json

import numpy as np

from scripts.run_exp29_gain39_timing import gain_ll, load_train, rich_kernel
from siclink.exp28_krr_assign.features import assign, krr, reliability
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def crossfit_correction(fit, counts, rate, weights):
    def transform(x):
        return 2 * np.sqrt((x + .375) * weights)

    train = transform(fit)
    residual = train - train.mean(1, keepdims=True)
    split = np.array_split(np.random.default_rng(30).permutation(len(fit)), 2)
    cov = []
    for ix in split:
        r = residual[ix].reshape(-1, residual.shape[-1])
        cov.append(r.T @ r / (len(ix) * (fit.shape[1] - 1)))
    totals = rate @ weights
    common = max(float(totals.mean()), .01)
    obs = transform(counts * (common / np.maximum(counts @ weights, .01))[:, None])
    pred = transform(rate * (common / np.maximum(totals, .01))[:, None])
    correction = np.zeros((len(counts), len(rate)))
    for source, held in ((cov[0],cov[1]), (cov[1],cov[0])):
        scale = np.sqrt(np.maximum(np.diag(source), .05))
        _, axes = np.linalg.eigh(source / (scale[:,None] * scale[None,:]))
        # Each direction's variance is estimated on disjoint training glyphs.
        axes = axes / scale[:,None]
        variance = np.sum(axes * (held @ axes), axis=0)
        excess = np.maximum(variance - 1, 0)
        projection = axes * np.sqrt(1 - 1 / (1 + .5 * excess))
        o, p = obs @ projection, pred @ projection
        correction += .5 * (.5 * np.sum(p*p, axis=1)[None,:] - o @ p.T)
    return correction


def main():
    paths = load_paths()
    demo = next(iter(load_train(paths.demo).values()))['X']
    smoke = crossfit_correction(np.stack((demo,demo[::-1]),axis=1),demo,demo+1,np.ones(demo.shape[1]))
    assert np.isfinite(smoke).all() and len(assign(smoke)) == len(demo)
    out = paths.runs/'exp30_crossfit_noise'
    previous = paths.runs/'exp29_gain39_t3'
    memo = ExactPairOCFMemo(previous/'exact_pairs.npz')
    memo.path = out/'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    blocks = load_train(paths.official)
    pics = np.load(paths.official/'train/pictures.npz')['images']
    pixels = ((pics >= 128)*255).astype(np.uint8)
    for fold, split in enumerate(make_fold_splits(pics,seed=0)[:2]):
        ids = split.seen_targets
        assert len(ids)==2408 and len(split.unseen_targets)==340
        kernel = rich_kernel(pixels[ids].astype(np.float32)/255)
        for mouse in ('mice1','mice2'):
            path = out/f'{mouse}_f{fold}.json'
            if path.exists():
                continue
            sessions = []
            for session in split.train_sessions:
                b = blocks[mouse,session]
                order = np.lexsort((b['ids'].astype(str),b['y']))
                assert np.array_equal(b['y'][order],np.repeat(np.arange(len(pixels)),4))
                sessions.append(b['X'][order].reshape(len(pixels),4,-1)[ids])
            means = [x[:,:3].mean(1) for x in sessions]
            gains = [m.mean(0) for m in means]
            pool,_ = krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],axis=0),kernel)
            saved = np.load(previous/f'{mouse}_f{fold}_pairs.npz')
            truth = np.tile(ids,len(sessions))
            assert len(truth)==7224 and np.array_equal(truth,saved['truth'])
            predictions = []
            for i,(x,mean,gain) in enumerate(zip(sessions,means,gains)):
                w = reliability(mean,x[:,0],kernel,power=.5)
                rate = .5*(krr(mean,kernel)[0]+pool*gain)
                base = gain_ll(x[:,3],rate,w)
                assert np.array_equal(ids[assign(base)],saved['pred'][0].reshape(3,-1)[i])
                corrections = crossfit_correction(x[:,:3],x[:,3],rate,w)
                predictions.extend(ids[assign(base+corrections)])
            arms = [*saved['pred'], predictions]
            scores = [eval_ocf_closed_bank(a,truth,pixels,memo,n_workers=6) for a in arms]
            result = dict(n=len(truth),ocf=[float(s.mean(dtype=np.float64)) for s in scores])
            for key,control in zip(('vs_notebook','vs_rank8'),scores[:2]):
                result[key] = paired_sample_bootstrap_z(scores[2],control,seed=42)
            path.write_text(json.dumps(result,indent=2))
            print(mouse,fold,result,flush=True)


if __name__ == '__main__':
    main()
