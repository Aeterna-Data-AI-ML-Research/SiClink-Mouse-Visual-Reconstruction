"""Full-fold Task 3 paired OCF for a shared-noise correction to gain_ll."""
import json

import numpy as np

from scripts.run_exp29_gain39_timing import gain_ll, load_train, rich_kernel
from siclink.exp28_krr_assign.features import assign, krr, reliability
from siclink.exp28_krr_assign.stage2b_common import MEMO
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def population_correction(fit, counts, rate, weights):
    # Estimate shared noise using only within-glyph training-repeat contrasts.
    def transform(x):
        return 2 * np.sqrt((x + .375) * weights)

    train = transform(fit)
    residual = (train - train.mean(axis=1, keepdims=True)).reshape(-1, train.shape[-1])
    cov = residual.T @ residual / (len(train) * (train.shape[1] - 1))
    scale = np.sqrt(np.maximum(np.diag(cov), .05))
    eigen, axes = np.linalg.eigh(cov / (scale[:, None] * scale[None, :]))
    # Shrink the top eight correlation eigenvalues halfway toward independence.
    strength = 1 - 1 / (1 + .5 * np.maximum(eigen[-8:] - 1, 0))
    projection = axes[:, -8:] * np.sqrt(strength) / scale[:, None]
    # Equalize weighted template totals before applying a shape-only correction.
    totals = rate @ weights
    common = max(float(np.mean(totals)), .01)
    templates = rate * (common / np.maximum(totals, .01))[:, None]
    observed = counts * (common / np.maximum(counts @ weights, .01))[:, None]
    obs, pred = transform(observed) @ projection, transform(templates) @ projection
    return .5 * (pred**2).sum(1)[None, :] - obs @ pred.T


def main():
    paths = load_paths()
    demo = next(iter(load_train(paths.demo).values()))['X']
    smoke = population_correction(np.stack([demo, demo[::-1]], axis=1), demo, demo+1, np.ones(demo.shape[1]))
    assert np.isfinite(smoke).all()
    blocks = load_train(paths.official)
    pics = np.load(paths.official / 'train/pictures.npz')['images']
    pixels = ((pics >= 128) * 255).astype(np.uint8)
    out = paths.runs / 'exp29_gain39_t3'
    out.mkdir(exist_ok=True)
    memo = ExactPairOCFMemo(MEMO)
    memo.path = out / 'exact_pairs.npz'
    if memo.path.exists():
        memo.load()
    for fold, split in enumerate(make_fold_splits(pics, seed=0)[:2]):
        ids = split.seen_targets
        assert len(ids) == 2408 and len(split.unseen_targets) == 340
        kern = rich_kernel(pixels[ids].astype(np.float32)/255)
        for mouse in ('mice1','mice2'):
            result_path = out / f'{mouse}_f{fold}.json'
            if result_path.exists():
                continue
            sessions = []
            for s in split.train_sessions:
                b = blocks[mouse, s]
                order = np.lexsort((b['ids'].astype(str), b['y']))
                assert np.array_equal(b['y'][order], np.repeat(np.arange(len(pics)),4))
                sessions.append(b['X'][order].reshape(len(pics),4,-1)[ids])
            means = [x[:, :3].mean(1) for x in sessions]
            gains = [m.mean(0) for m in means]
            pool, _ = krr(np.mean([m / np.maximum(g,.001) for m,g in zip(means,gains)], axis=0),kern)
            predictions = [[], []]
            for trials, mean, gain in zip(sessions,means,gains):
                rate = .5*(krr(mean,kern)[0] + pool*gain)
                w = reliability(mean,trials[:,0],kern,power=.5)
                count = trials[:,3]
                base = gain_ll(count,rate,w)
                cand = base + population_correction(trials[:,:3],count,rate,w)
                for arm, matrix in zip(predictions,(base,cand)):
                    arm.extend(ids[assign(matrix)])
            truth = np.tile(ids,len(sessions))
            assert len(truth) == 7224
            np.savez_compressed(out/f'{mouse}_f{fold}_pairs.npz',truth=truth,pred=predictions)
            scores = [eval_ocf_closed_bank(pred,truth,pixels,memo,n_workers=6) for pred in predictions]
            pair = paired_sample_bootstrap_z(scores[1],scores[0],seed=42)
            result = dict(n=len(truth),ocf=[float(v.mean()) for v in scores],**{k:pair[k] for k in ('z','delta_mean','ci95')})
            result_path.write_text(json.dumps(result, indent=2))
            print(mouse, fold, result, flush=True)


if __name__ == '__main__':
    main()
