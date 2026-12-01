"""Train-only Exp28 comparison using canonical seen-glyph folds."""
import json
from pathlib import Path

import numpy as np

from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import assign, build_kernels, krr, poisson_ll, reliability
from siclink.exp28_krr_assign.stage2b_common import png_parity_scores
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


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
    return poisson_ll(count, n, rate, w), timing_term(count, rate, w)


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
    out = paths.runs / "exp29_timing"
    out.mkdir(exist_ok=True)
    for fold, split in enumerate(make_fold_splits(pics, seed=0)[:2]):
        ids = split.seen_targets
        assert len(ids) == 2408 and len(split.unseen_targets) == 340
        bank = (pics[ids] >= 128).astype(np.float32)
        kern = build_kernels(bank, bank[:1])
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
            values = []
            for matrix in (base, cand):
                pred = ids[assign(matrix)]
                values.append(png_parity_scores(pred, ids, pics))
            result["ocf"] = [float(x.mean()) for x in values]
            result["z"] = float(paired_sample_bootstrap_z(values[1], values[0], seed=42)["z"])
            (out / f"{mouse}_f{fold}.json").write_text(json.dumps(result, indent=2))
            print(mouse, fold, result, flush=True)


if __name__ == "__main__":
    main()
