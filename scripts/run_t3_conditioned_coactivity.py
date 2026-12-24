"""Task 3 V1 co-firing evidence conditioned on rate and population timing."""
import json
import time

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax
from sklearn.cluster import KMeans

from scripts import run_t3_stroke_map as t3
from scripts.run_exp166_t3_hungarian import fold_context
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths


OUT = t3.RUNS / "t3_conditioned_coactivity"
FEATURE_CACHE = load_paths().root / ".cache_tmp" / "t3_conditioned_coactivity"
N = 2408
GROUPS = 6
FINE_BINS = 50
COARSE_BINS = 10
PER_COARSE = 5
FINE_SAMPLES = 150  # 5 ms, 30 kHz
EPOCH = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])  # first 25 ms are omitted
N_EPOCHS = 3
ALPHA = 0.10
SEED = 21603
ARMS = ("exp70", "unit", "unit_jitter", "group", "group_jitter")


def read_events(root, entry):
    with np.load(root / entry["path"], allow_pickle=True) as z:
        ptr = z["trial_ptr"]
        trial = np.repeat(np.arange(len(ptr) - 1, dtype=np.int64), np.diff(ptr))
        samples = z["spike_samples"].astype(np.int64)
        units = z["unit_index"].astype(np.int64)
        fine = samples // FINE_SAMPLES
        assert fine.min() >= 0 and fine.max() < FINE_BINS
        use = fine >= PER_COARSE
        if entry["split"] == "train":
            truth = z["target"]
            order = np.lexsort((z["sample_ids"].astype(str), truth))
            assert np.array_equal(truth[order], np.repeat(np.arange(2748), 4))
        else:
            order = np.arange(len(ptr) - 1)
        return (trial[use], fine[use], units[use]), order


def shuffled_units(trial, fine, unit, rng):
    """Exchange unit labels within 25 ms strata while retaining all spike times."""
    strata = trial * COARSE_BINS + fine // PER_COARSE
    original = np.argsort(strata, kind="stable")
    permuted = np.lexsort((rng.random(len(strata)), strata))
    shuffled = np.empty_like(unit)
    shuffled[original] = unit[permuted]
    return shuffled


def coactivity(trial, fine, unit, n_trial, groups, n_groups):
    n_unit = len(groups)
    event = trial * FINE_BINS + fine
    coarse_event = trial * COARSE_BINS + fine // PER_COARSE
    population = np.bincount(event, minlength=n_trial * FINE_BINS).reshape(-1, PER_COARSE)
    total = population.sum(1)
    pair_total = (population * (population - 1)).sum(1)
    # Under the conditional shuffle, each ordered pair of spikes has the same
    # probability of sharing a fine bin within its fixed coarse interval.
    pair_probability = pair_total / np.maximum(total * (total - 1), 1)

    unique_fine, fine_inverse, fine_counts = np.unique(event * n_unit + unit, return_inverse=True, return_counts=True)
    unique_coarse, coarse_counts = np.unique(coarse_event * n_unit + unit, return_counts=True)
    coarse_by_unit = unique_coarse // n_unit
    unit_indices = unique_coarse % n_unit
    unit_expected = coarse_counts * (total[coarse_by_unit] - coarse_counts) * pair_probability[coarse_by_unit]
    epoch_by_coarse = np.tile(EPOCH, n_trial)
    # Ordered coincidences for each unit with all *other* units.
    obs_indices = (trial * N_EPOCHS + epoch_by_coarse[coarse_event]) * n_unit + unit
    exp_indices = (coarse_by_unit // COARSE_BINS * N_EPOCHS + epoch_by_coarse[coarse_by_unit]) * n_unit + unit_indices
    obs = np.bincount(obs_indices, weights=population.ravel()[event] - fine_counts[fine_inverse],
                      minlength=n_trial * N_EPOCHS * n_unit)
    expected = np.bincount(exp_indices, weights=unit_expected, minlength=len(obs))
    unit_residual = ((obs - expected) / np.sqrt(1 + expected)).reshape(n_trial, -1).astype(np.float32)

    # Test coupling between functionally grouped neurons, including distinct
    # neurons within the same group. Remove same-neuron pairs before comparison.
    grouped = np.bincount(event * n_groups + groups[unit], minlength=n_trial * FINE_BINS * n_groups)
    grouped = grouped.reshape(-1, PER_COARSE, n_groups).astype(np.float32)
    fine_coarse = (unique_fine // n_unit) // PER_COARSE
    fine_group = groups[unique_fine % n_unit]
    own_observed = np.bincount(fine_coarse * n_groups + fine_group, weights=fine_counts * (fine_counts - 1),
                              minlength=len(total) * n_groups).reshape(len(total), n_groups)
    own_expected_pairs = np.bincount(coarse_by_unit * n_groups + groups[unit_indices],
                                     weights=coarse_counts * (coarse_counts - 1),
                                     minlength=len(total) * n_groups).reshape(len(total), n_groups)
    first, second = np.triu_indices(n_groups)
    diag = first == second
    observed = (grouped[..., first] * grouped[..., second]).sum(1)
    regular = grouped.sum(1)
    potential = regular[:, first] * regular[:, second]
    observed[:, diag] -= regular + own_observed
    potential[:, diag] -= regular + own_expected_pairs
    expected = potential * pair_probability[:, None]
    observed = observed.reshape(n_trial, COARSE_BINS, -1)
    expected = expected.reshape(n_trial, COARSE_BINS, -1)
    group_residual = []
    for epoch in range(N_EPOCHS):
        windows = EPOCH == epoch
        e = expected[:, windows].sum(1)
        group_residual.append((observed[:, windows].sum(1) - e) / np.sqrt(1 + e))
    return unit_residual, np.concatenate(group_residual, axis=1).astype(np.float32)


def group_units(blocks, ids, n_unit):
    tuning = []
    for (trial, _, unit), order in blocks:
        counts = np.bincount(trial * n_unit + unit, minlength=len(order) * n_unit)
        rate = counts.reshape(-1, n_unit)[order].reshape(2748, 4, n_unit)[ids, :3].mean(1)
        rate -= rate.mean(0)
        tuning.append(rate / np.maximum(rate.std(0), 0.10))
    patterns = np.mean(tuning, axis=0).T
    return KMeans(n_clusters=GROUPS, n_init=8, random_state=SEED).fit_predict(patterns)


def extract(ctx, mouse):
    fold, ids = ctx["f"], ctx["ids"]
    path = FEATURE_CACHE / f"f{fold}_{mouse}.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            return {arm: z[arm] for arm in ARMS[1:]}
    entries = [next(b for b in ctx["blocks"] if b["split"] == "train" and (b["mouse"], b["session"]) == (mouse, s))
               for s in ctx["sp"].train_sessions]
    n_unit = entries[0]["n_units"]
    blocks = [read_events(ctx["root"], entry) for entry in entries]
    groups = group_units(blocks, ids, n_unit)
    rng = np.random.default_rng(SEED + 10 * fold + int(mouse[-1]))
    features = {arm: [] for arm in ARMS[1:]}
    for (trial, fine, unit), order in blocks:
        real = coactivity(trial, fine, unit, len(order), groups, GROUPS)
        shuffled = coactivity(trial, fine, shuffled_units(trial, fine, unit, rng), len(order), groups, GROUPS)
        for key, x in zip(("unit", "group", "unit_jitter", "group_jitter"), (*real, *shuffled)):
            features[key].append(x[order].reshape(2748, 4, -1)[ids])
    features = {arm: np.stack(x) for arm, x in features.items()}
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, ids=ids, groups=groups, **features)
    tmp.replace(path)
    print(fold, mouse, "coactivity extracted", np.bincount(groups, minlength=GROUPS).tolist(), flush=True)
    return features


def evidence(features, smooth):
    """Shrink same-glyph templates and whiten with source-repeat residuals alone."""
    train = features[:, :, :3]
    gallery = train.mean(2)
    means = train.mean((1, 2), keepdims=False)
    raw = gallery - means[:, None]
    template = 0.5 * raw + 0.5 * raw.mean(0)
    template = 0.65 * template + 0.35 * (smooth @ template)
    error = (train - gallery[:, :, None]).reshape(-1, train.shape[-1])
    cov = error.T @ error / (len(error) * (2 / 3))
    diag = np.diag(cov).copy()
    cov = 0.5 * cov + np.diag(0.5 * diag + max(0.05 * float(np.median(diag)), 0.01))
    d = cov.shape[0]
    coef = solve(cov, template.reshape(-1, d).T, assume_a="pos").T.reshape(template.shape)
    score = (features[:, :, 3] - means[:, None]) @ coef.transpose(0, 2, 1) - 0.5 * (template * coef).sum(-1)[:, None]
    score -= score.mean(-1, keepdims=True)
    score /= np.maximum(score.std(-1, keepdims=True), 1e-5)
    assert np.isfinite(score).all()
    return score


def demo():
    root = load_paths().demo
    entry = next(e for e in json.loads((root / "catalog.json").read_text())["blocks"] if e.get("task") == "task1")
    (trial, fine, unit), order = read_events(root, entry)
    groups = np.arange(entry["n_units"]) % GROUPS
    shuffled = shuffled_units(trial, fine, unit, np.random.default_rng(SEED))
    strata = (trial * COARSE_BINS + fine // PER_COARSE) * len(groups)
    np.testing.assert_array_equal(np.sort(strata + unit), np.sort(strata + shuffled))
    unit_a, group_a = coactivity(trial, fine, unit, len(order), groups, GROUPS)
    assert np.isfinite(unit_a).all() and np.isfinite(group_a).all()
    # Two spikes in the same 5 ms bin are fully predicted by the conditional null.
    unit_b, group_b = coactivity(np.array([0, 0]), np.array([5, 5]), np.array([0, 1]), 1, np.array([0, 1]), 2)
    assert not np.any(unit_b) and not np.any(group_b)
    x = unit_a[:20].reshape(1, 5, 4, -1)
    assert evidence(x, np.eye(5, dtype=np.float32)).shape == (1, 5, 5)


def evaluate(ctx, mouse, memo):
    f, ids = ctx["f"], ctx["ids"]
    path = OUT / f"f{f}_{mouse}.npz"
    if path.exists():
        with np.load(path) as z:
            return dict(z)
    features = extract(ctx, mouse)
    with np.load(t3.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        frozen = z["revised"]
    with np.load(t3.EXP70 / f"f{f}_{mouse}.npz") as z:
        reference = {k: z[k] for k in ("truth", "pred", "score", "new")}
    truth = np.tile(ids, 3)
    np.testing.assert_array_equal(truth, reference["truth"])
    kernel = ctx["kernel"]
    smooth = (kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32)
    base_logits = np.log(np.maximum(frozen, 1e-30))
    result = {}
    for arm in ARMS:
        post = frozen
        if arm != "exp70":
            term = evidence(features[arm], smooth)
            solo = np.concatenate([t3.hit100(b) for b in term])
            result[arm + "_solo_r100"] = solo
            post = softmax(base_logits + ALPHA * term, axis=-1)
        pred = ids[(post @ ctx["utility"].T).argmax(-1).ravel()]
        hit = np.concatenate([t3.hit100(b) for b in post])
        exact = eval_ocf_closed_bank(pred, truth, ctx["pix"], memo, n_workers=4)
        assert exact.shape == (3 * N,)
        if arm == "exp70":
            np.testing.assert_array_equal(pred, reference["pred"])
            np.testing.assert_array_equal(hit, reference["new"])
            np.testing.assert_allclose(exact, reference["score"], rtol=0, atol=1e-4)
        result.update({arm + "_score": exact, arm + "_hit": hit, arm + "_pred": pred})
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **result)
    tmp.replace(path)
    return result


def summary(cells, fold):
    def vec(k):
        return np.concatenate([d[k] for d in cells])

    ctrl = vec("exp70_score")
    out = {}
    for arm in ARMS:
        score, hit = vec(arm + "_score"), vec(arm + "_hit")
        out[arm] = dict(rows=len(score), exact_ocf=t3.stats(score, ctrl, N, SEED + fold),
                        recall100_pct=t3.stats(100 * hit, 100 * vec("exp70_hit"), N, SEED + fold),
                        changes=int(np.sum(vec(arm + "_pred") != vec("exp70_pred"))))
        if arm != "exp70":
            out[arm]["standalone_recall100_pct"] = float(100 * vec(arm + "_solo_r100").mean())
    return out


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    demo()
    start = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    FEATURE_CACHE.mkdir(exist_ok=True, parents=True)
    path = OUT / "REPORT.json"
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, alpha=ALPHA, seed=SEED,
                  fine_ms=5, coarse_ms=25, epochs_ms=((25, 75), (75, 150), (150, 250)), groups=GROUPS,
                  protocol="Test single-trial coincident spikes across distinct units in 5 ms bins. Condition on each unit's 25 ms count and the population 5 ms spike histogram. Compute unit-to-population and pairwise tuning-group coactivity. Train group and feature templates on repeats 1–3 of source days, score repeat 4 on both mice and full folds. Add .10 times the standardized likelihood to frozen exp70. Negative controls train and score on coarse-bin conditional spike-label permutations.")
    for f in (0, 1):
        ctx = fold_context(f)
        local = OUT / f"pairs_f{f}.npz"
        seed = t3.RUNS / f"t3_conditional_temporal_pattern/pairs_f{f}.npz"
        memo = ExactPairOCFMemo(local if local.exists() else seed)
        memo.path = local
        cells = []
        report["folds"][str(f)] = fold = {}
        for mouse in t3.MICE:
            d = evaluate(ctx, mouse, memo)
            cells.append(d)
            fold[mouse] = summary([d], f)
            print(f, mouse, {a: round(v["exact_ocf"]["delta_mean"], 4) for a, v in fold[mouse].items()}, flush=True)
            t3.save_json(path, report)
        fold["pooled"] = summary(cells, f)
        t3.save_json(path, report)
    report["promotion_gate_pass"] = {arm: all(
        fold["pooled"][arm]["exact_ocf"]["delta_mean"] >= 0.30
        and fold["pooled"][arm]["exact_ocf"]["z"] >= 2.5
        and fold["pooled"][arm]["exact_ocf"]["candidate"] > fold["pooled"][arm + "_jitter"]["exact_ocf"]["candidate"]
        for fold in report["folds"].values()
    ) for arm in ("group", "unit")}
    report["wall_s"] = time.monotonic() - start
    t3.save_json(path, report)


if __name__ == "__main__":
    main()
