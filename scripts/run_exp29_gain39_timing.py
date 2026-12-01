"""Train-only 39.449 notebook comparison using canonical seen-glyph folds."""
import json
from scipy.ndimage import gaussian_filter

import numpy as np

from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import assign, glyph_features, krr, reliability, sqdist
from siclink.exp28_krr_assign.stage2b_common import png_parity_scores
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def rich_kernel(bank):
    # Append the new coarse ink channel and four sigma-4 contour channels.
    features = [glyph_features(bank), gaussian_filter(bank, (0, 4, 4))[:, 4::8, 4::8].reshape(len(bank), -1)]
    xx, xy, yy = [gaussian_filter(bank, (0, 4, 4), order=o) for o in ((0,2,0), (0,1,1), (0,0,2))]
    for angle in np.arange(4) * np.pi / 4:
        c, s = np.cos(angle), np.sin(angle)
        contour = c*c*xx + 2*c*s*xy + s*s*yy
        features.append(gaussian_filter(contour**2, (0,6,6))[:,4::8,4::8].reshape(len(bank), -1))
    features = np.concatenate(features, axis=1)
    features = (features - features.mean(0)) / (features.std(0) + 1e-6)
    d = sqdist(features, features)
    kernel = np.exp(-d / (2*np.median(d))).astype(np.float64)
    half = np.random.default_rng(1).permutation(len(bank))
    return dict(K_tt=kernel, K_ct=kernel[:1], K_inv=np.linalg.inv(kernel + np.eye(len(bank))),
                lam=1., HA=half[:len(bank)//2], HB=half[len(bank)//2:])


def gain_ll(count, rate, w):
    rate = np.maximum(rate, .01)
    weighted = count * w
    return weighted @ np.log(rate).T - weighted.sum(1, keepdims=True) * np.log((rate*w).sum(1))


def timing_term(count, rate, weight):
    # Factor the six-window Poisson score into total-rate and conditional timing.
    rates = np.maximum(rate, .01).reshape(len(rate), -1, 6)
    fractions = rates / rates.sum(axis=2, keepdims=True)
    return (count * weight) @ np.log(fractions.reshape(rate.shape)).T


def load_train(root):
    blocks = {}
    for e in json.loads((root / "catalog.json").read_text())["blocks"]:
        if e["split"] == "train":
            blocks[e["mouse"], e["session"]] = load_block(root / e["path"], e["n_units"])
    return blocks


def evaluate(fit, observed, kern):
    means = np.mean([x.mean(1) for x in fit], axis=0)
    pred, _ = krr(means, kern)
    rate = .75 * pred + .25 * means
    first = np.mean([x[:, 0] for x in fit], axis=0)
    w = reliability(means, first, kern)
    count = observed.sum(axis=1)
    n = observed.shape[1]
    rate *= np.clip((count.mean(0)/n + .001)/(rate.mean(0) + .001), .25, 4)
    return gain_ll(count, rate, w), timing_term(count, rate, w)


def recall(scores):
    correct = np.diag(scores)
    return float(np.mean(np.sum(scores > correct[:, None], axis=1) < 20))


def main():
    paths = load_paths()
    demo = next(iter(load_train(paths.demo).values()))["X"]
    smoke = timing_term(demo, demo + 1, np.ones(demo.shape[1]))
    assert len(assign(smoke)) == len(demo) and np.isfinite(smoke).all()
    print("Demo passed", flush=True)
    blocks = load_train(paths.official)
    pics = np.load(paths.official / "train/pictures.npz")["images"]
    out = paths.runs / "exp29_gain39_timing"
    out.mkdir(exist_ok=True)
    for fold, split in enumerate(make_fold_splits(pics, seed=0)[:2]):
        ids = split.seen_targets
        assert len(ids) == 2408 and len(split.unseen_targets) == 340
        bank = (pics[ids] >= 128).astype(np.float32)
        kern = rich_kernel(bank)
        for mouse in ("mice1", "mice2"):
            trials = {}
            for session in [*split.train_sessions, split.heldout_session]:
                block = blocks[mouse, session]
                order = np.lexsort((block["ids"].astype(str), block["y"]))
                assert np.array_equal(block["y"][order], np.repeat(np.arange(len(pics)), 4))
                trials[session] = block["X"][order].reshape(len(pics), 4, -1)[ids]
            fit = [trials[s][:, :3] for s in split.train_sessions]
            assert sum(len(x) for x in fit) == 7224
            # Inner held session and outer held session never contribute templates.
            inner, term = evaluate(fit[:2], fit[2], kern)
            weights = (0, -.5, .5, 1.)
            weight = max(weights, key=lambda v: recall(inner + v * term))
            base, term = evaluate(fit, trials[split.heldout_session], kern)
            cand = base + weight * term
            result = {"weight":weight, "n":len(ids), "recall20":[recall(base), recall(cand)]}
            print(mouse, fold, result, flush=True)
            base_ids = ids[assign(base)]
            base_scores = png_parity_scores(base_ids, ids, pics)
            cand_ids = ids[assign(cand)] if weight else base_ids
            # Reuse exact paired values for identical assignments; the on-disk
            # OCF memo rounds to float32, which can create spurious tiny deltas.
            cand_scores = (base_scores if np.array_equal(cand_ids, base_ids)
                           else png_parity_scores(cand_ids, ids, pics))
            values = [base_scores, cand_scores]
            result["ocf"] = [float(x.mean()) for x in values]
            result["z"] = float(paired_sample_bootstrap_z(values[1], values[0], seed=42)["z"])
            (out / f"{mouse}_f{fold}.json").write_text(json.dumps(result, indent=2))
            print(mouse, fold, result, flush=True)


if __name__ == "__main__":
    main()
