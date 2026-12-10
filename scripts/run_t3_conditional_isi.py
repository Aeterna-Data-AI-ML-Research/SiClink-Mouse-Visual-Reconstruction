"""Task 3: count-conditioned short inter-spike intervals against frozen exp70."""
import json

import numpy as np
from scipy.special import softmax

from scripts.exp40_portable import corrected_utility
from scripts.run_t3_first_spike_order import C166, EXP70, PATHS, summarize
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT
from siclink.validation import make_fold_splits

OUT = PATHS.runs / "t3_conditional_isi"
EDGES = np.array([900, 2100, 3300, 4800, 6900])  # exp70's four windows at 30 kHz
SHORT_GAP = 120  # 4 ms
COUNT_CAP = 8
PRIOR_GAPS = 8
ALPHA = .10
SHUFFLE_SEED = 19703
ARMS = ("shipped", "conditional_isi", "shuffled_gallery")


def extract_intervals(root, entry):
    """Count spikes and short adjacent same-unit gaps within each coarse window."""
    with np.load(root / entry["path"], allow_pickle=True) as data:
        ptr = data["trial_ptr"]
        timestamps = data["spike_samples"]
        trials = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
        bins = np.searchsorted(EDGES, timestamps, side="right") - 1
        use = (bins >= 0) & (bins < len(EDGES) - 1)
        n_features = entry["n_units"] * (len(EDGES) - 1)
        groups = trials[use] * n_features + data["unit_index"][use] * (len(EDGES) - 1) + bins[use]
        ts = timestamps[use].astype(np.int64)
        order = np.lexsort((ts, groups))
        groups, ts = groups[order], ts[order]
        quick = (groups[1:] == groups[:-1]) & (np.diff(ts) <= SHORT_GAP)
        shape = (len(ptr) - 1, n_features)
        counts = np.bincount(groups, minlength=np.prod(shape)).reshape(shape)
        short = np.bincount(groups[1:][quick], minlength=np.prod(shape)).reshape(shape)
        if entry["split"] == "train":
            labels = data["target"]
            order = np.lexsort((data["sample_ids"].astype(str), labels))
            assert np.array_equal(labels[order], np.repeat(np.arange(2748), 4))
            return counts[order].reshape(2748, 4, -1), short[order].reshape(2748, 4, -1)
        return counts, short


def fit_day(count, short):
    """Estimate a nuisance short-gap probability per neuron, window and count bin."""
    trials = np.maximum(count - 1, 0).astype(np.float32)
    pooled = (short.sum((0, 1)) + 1) / (trials.sum((0, 1)) + 2)
    bins = np.minimum(count, COUNT_CAP)
    rate = np.empty((COUNT_CAP + 1, count.shape[-1]), dtype=np.float32)
    for k in range(COUNT_CAP + 1):
        which = bins == k
        rate[k] = ((short * which).sum((0, 1)) + 24 * pooled) / ((trials * which).sum((0, 1)) + 24)
    expect = rate[bins, np.arange(count.shape[-1])] * trials
    return rate, (short - expect).sum(1).astype(np.float32), trials.sum(1)


def isi_term(query_count, query_short, rate, glyph_residual, glyph_trials):
    """Score signed excess short gaps using a shrunk per-glyph probability offset."""
    denom = np.maximum(query_count - 1, 0).astype(np.float32)
    p = rate[np.minimum(query_count, COUNT_CAP), np.arange(query_count.shape[-1])]
    offset = glyph_residual / (glyph_trials + PRIOR_GAPS)
    # The cross term rewards agreement of excess gaps. The quadratic term
    # penalizes large offsets when the query has enough gaps to test them.
    precision = 1 / np.maximum(p * (1 - p), .10)
    residual = (query_short.astype(np.float32) - denom * p) * precision
    likelihood = residual @ offset.T - .5 * ((denom * precision) @ np.square(offset).T)
    likelihood -= likelihood.mean(1, keepdims=True)
    term = likelihood / np.maximum(likelihood.std(1, keepdims=True), 1e-6)
    assert np.isfinite(term).all()
    return term


def demo_smoke():
    root = PATHS.demo
    entry = next(e for e in json.loads((root / "catalog.json").read_text())["blocks"] if e.get("task") == "task1")
    count, short = extract_intervals(root, entry)
    assert np.all(short <= np.maximum(count - 1, 0))
    count, short = count[:20].reshape(5, 4, -1), short[:20].reshape(5, 4, -1)
    fit = fit_day(count[:, :3], short[:, :3])
    evidence = isi_term(count[:, 3], short[:, 3], *fit)
    assert evidence.shape == (5, 5)
    np.testing.assert_allclose(isi_term(count[::-1, 3], short[::-1, 3], *fit), evidence[::-1], atol=1e-5)
    assert not np.any(isi_term(np.zeros_like(count[:, 3]), np.zeros_like(short[:, 3]), *fit))


def augment_blocks(fold, mouse, split, utility, entries, pixels, memo):
    checkpoint = OUT / f"f{fold}_{mouse}.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as data:
            return dict(data)
    ids = split.seen_targets
    n = len(ids)
    days = []
    for session in split.train_sessions:
        entry = next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, session))
        counts, short = extract_intervals(PATHS.official, entry)
        days.append((counts[ids], short[ids]))
    fits = [fit_day(count[:, :3], short[:, :3]) for count, short in days]
    total_residual = sum(fit[1] for fit in fits)
    total_gaps = sum(fit[2] for fit in fits)
    with np.load(C166 / "cache" / f"revised_f{fold}_{mouse}.npz") as data:
        frozen = data["revised"]
    with np.load(EXP70 / f"f{fold}_{mouse}.npz") as data:
        old_pred, old_score = data["pred"], data["score"]
    assert frozen.shape == (3, 2408, 2408) and old_pred.shape == old_score.shape == (7224,)
    chosen = {arm: [] for arm in ARMS}
    coverage = []
    rng = np.random.default_rng(SHUFFLE_SEED + 10 * fold + int(mouse[-1]))
    for block, ((counts, short), (rate, residual, gaps)) in enumerate(zip(days, fits)):
        perm = rng.permutation(n)
        inverse = np.argsort(perm)
        # Other days contribute half as much per repeat as the matched day.
        term = isi_term(counts[perm, 3], short[perm, 3], rate, .5 * (total_residual + residual), .5 * (total_gaps + gaps))
        coverage.append(float(np.maximum(counts[:, 3]-1, 0).sum(1).mean()))
        p = frozen[block][perm]
        base = ids[(p @ utility.T).argmax(1)][inverse]
        np.testing.assert_array_equal(base, old_pred.reshape(3, n)[block])
        chosen["shipped"].append(base)
        logp = np.log(np.maximum(p.astype(np.float64), 1e-30))
        for arm, evidence in (("conditional_isi", term), ("shuffled_gallery", term[:, rng.permutation(n)])):
            pred = (softmax(logp + ALPHA * evidence, axis=1) @ utility.T).argmax(1)
            chosen[arm].append(ids[pred][inverse])
    record = dict(truth=np.tile(ids, 3), mean_eligible_gaps=coverage)
    for arm, blocks in chosen.items():
        pred = np.concatenate(blocks)
        scores = eval_ocf_closed_bank(pred, record["truth"], pixels, memo, n_workers=4)
        assert scores.shape == (7224,) and np.isfinite(scores).all()
        if arm == "shipped":
            np.testing.assert_allclose(scores, old_score, rtol=0, atol=1e-4)
        record["pred_" + arm], record["score_" + arm] = pred, scores
    partial = checkpoint.with_suffix(".partial.npz")
    np.savez_compressed(partial, **record)
    partial.replace(checkpoint)
    return record


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    demo_smoke()
    OUT.mkdir(parents=True, exist_ok=True)
    images = np.load(PATHS.official / "train/pictures.npz")["images"]
    pixels = (images >= 128).astype(np.uint8) * 255
    entries = json.loads((PATHS.official / "catalog.json").read_text())["blocks"]
    splits = make_fold_splits(images, seed=0)
    report = dict(
        folds={}, alpha=ALPHA, short_gap_ms=4, edges_ms=(EDGES / 30).tolist(),
        count_cap=COUNT_CAP, glyph_prior_gaps=PRIOR_GAPS, nuisance_prior_gaps=24,
        shuffle_seed=SHUFFLE_SEED, ALLOW_KAGGLE_SUBMIT=False,
        protocol="Full exp70 CV. Repeats 1–3 train count-conditional gap frequencies by neuron and coarse window. Same-day glyph evidence is weighted twice per repeat and all training days are within each frozen fold. Repeat 4 is held out on three days per mouse. Same fixed alpha both folds. Negative control permutes the new evidence's candidate columns.",
    )
    path = OUT / "REPORT.json"
    for f in (0, 1):
        split = splits[f]
        assert len(np.unique(split.seen_targets)) == 2408 and len(split.train_sessions) == 3
        utility = np.load(PATHS.runs / "exp40_expected_utility" / f"utility_f{f}.npy")
        with np.load(PATHS.runs / "exp43_matrix_completion" / f"correction_f{f}.npz") as data:
            utility = corrected_utility(utility, dict(data))
        cache = OUT / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(cache if cache.exists() else C166 / f"pairs_f{f}.npz")
        memo.path = cache
        records = []
        for mouse in ("mice1", "mice2"):
            row = augment_blocks(f, mouse, split, utility, entries, pixels, memo)
            records.append(row)
            print(f, mouse, {a: round(float(row["score_" + a].mean()), 5) for a in ARMS}, flush=True)
        scores = {a: summarize(records, a) for a in ARMS}
        report["folds"][str(f)] = dict(
            scores, rows=sum(len(r["truth"]) for r in records),
            mean_eligible_gaps=[np.asarray(r["mean_eligible_gaps"]).tolist() for r in records],
        )
        path.write_text(json.dumps(report, indent=2, allow_nan=False))
    report["promotion_gate_pass"] = all(
        result["conditional_isi"]["paired"]["delta_mean"] >= .30
        and result["conditional_isi"]["paired"]["z"] >= 2.5
        and result["conditional_isi"]["ocf"] > result["shuffled_gallery"]["ocf"]
        for result in report["folds"].values()
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
