"""Task 3 rate likelihood with shared, trial-specific gain within neuron groups."""
import time

import numpy as np
from scipy.linalg import eigh
from scipy.special import gammaln, softmax
from sklearn.cluster import KMeans

from scripts import run_t3_stroke_map as t3
from scripts.run_exp166_t3_hungarian import fold_context, mouse_raw
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths


OUT = t3.RUNS / "t3_population_gain"
GROUPS = 6
WINDOWS = ((3, 7), (7, 11), (11, 16), (16, 23))
ALPHA = 0.10
SEED = 21703
N = 2408
ARMS = ("exp70", "global_rate", "group_rate", "shuffled_groups", "group_correction")


def counts(raw):
    return np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], axis=-1).astype(np.float32)


def group_neurons(train, n_groups):
    firing = 2 * np.sqrt(train.sum(-1) + 0.375)
    residual = firing - firing.mean(2, keepdims=True)
    flat = residual.reshape(-1, residual.shape[-1])
    z = flat / np.maximum(flat.std(0), 0.10)
    covariance = z.T @ z / len(z)
    d = len(covariance)
    values, vectors = eigh(covariance, subset_by_index=(d - n_groups, d - 1))
    embedding = vectors * np.sqrt(np.maximum(values, 0))
    return KMeans(n_clusters=n_groups, n_init=8, random_state=SEED).fit_predict(embedding)


def estimate_gain(group_totals):
    """Method of moments for excess variance across same-stimulus repeat pairs."""
    total = group_totals.sum(-1)
    proportion = group_totals / np.maximum(total[..., None], 1)
    # Within-repeat factorial moments remove the multinomial sampling term.
    same = (group_totals * (group_totals - 1)).sum(-1) / np.maximum(total * (total - 1), 1)
    excess = sensitivity = 0.0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        use = (total[:, :, i] >= 2) & (total[:, :, j] >= 2)
        different = (proportion[:, :, i][use] * proportion[:, :, j][use]).sum(-1)
        excess += float((0.5 * (same[:, :, i][use] + same[:, :, j][use]) - different).sum())
        sensitivity += float((1 - different).sum())
    rho = np.clip(excess / max(sensitivity, 1e-8), 0, 1 / 9)
    return float(1 / rho - 1) if rho > 1e-6 else None


def correction(group_counts, candidate_mass, kappa):
    """Dirichlet-multinomial minus multinomial group-mass likelihood, up to row constants."""
    out = np.zeros((len(group_counts), len(candidate_mass)), dtype=np.float64)
    if kappa is None:
        return out.astype(np.float32)
    for count, mass in zip(group_counts.T, candidate_mass.T):
        alpha = kappa * mass.astype(np.float64)
        out += gammaln(count[:, None] + alpha) - gammaln(alpha) - count[:, None] * np.log(alpha)
    out -= out.mean(1, keepdims=True)
    return out.astype(np.float32)


def likelihoods(features, smooth, rng, n_groups=GROUPS):
    ndays, n, _, nunit, nwin = features.shape
    train = features[:, :, :3]
    gallery = train.mean(2).reshape(ndays, n, -1)
    # Reuse the same source smoothing and gallery priors for every likelihood.
    rate = np.maximum(0.25 * gallery + 0.75 * (smooth @ gallery), .01)
    rate = 0.5 * rate + 0.5 * rate.mean(0)
    rate /= rate.sum(-1, keepdims=True)
    q = features[:, :, 3].reshape(ndays, n, -1)
    global_ll = q @ np.log(rate).transpose(0, 2, 1)
    global_ll -= global_ll.mean(-1, keepdims=True)
    scale = np.maximum(global_ll.std(-1, keepdims=True), 1e-5)
    groups = group_neurons(train, n_groups)
    group_arms = (("group_rate", groups), ("shuffled_groups", rng.permutation(groups)))
    corrections, report = {}, {}
    for name, membership in group_arms:
        mask = np.eye(n_groups, dtype=np.float32)[np.repeat(membership, nwin)]
        source_groups = train.reshape(ndays, n, 3, nunit * nwin) @ mask
        kappa = estimate_gain(source_groups)
        mass = np.maximum(rate @ mask, 1e-8)
        mass /= mass.sum(-1, keepdims=True)
        group_q = q @ mask
        corrections[name] = np.stack([correction(x, p, kappa) for x, p in zip(group_q, mass)]) / scale
        report[name] = dict(concentration=kappa, neuron_group_sizes=np.bincount(membership, minlength=n_groups).tolist())
    global_z = global_ll / scale
    return dict(global_rate=global_z, group_rate=global_z + corrections["group_rate"],
                shuffled_groups=global_z + corrections["shuffled_groups"], group_correction=corrections["group_rate"]), report


def demo():
    from siclink.exp28_krr_assign.baseline import load_block

    paths = load_paths()
    d = load_block(paths.demo / "train/mice1/session1.npz", 134, [(i, i + 1) for i in range(25)])
    raw = np.resize(d["X"], (5, 4, 134, 25))
    features = np.stack([counts(raw), counts(raw[::-1])])
    logits, _ = likelihoods(features, np.eye(5, dtype=np.float32), np.random.default_rng(SEED))
    assert all(x.shape == (2, 5, 5) and np.isfinite(x).all() for x in logits.values())
    np.testing.assert_array_equal(correction(np.array([[4, 0]]), np.array([[0.5, 0.5]]), None), [[0]])
    np.testing.assert_allclose(correction(np.array([[4, 0]]), np.array([[0.5, 0.5]]), 10), [[0]])


def summarize(cells, fold):
    def vec(k):
        return np.concatenate([c[k] for c in cells])

    ctrl, ref_hits = vec("exp70_score"), vec("exp70_hits")
    return {arm: dict(rows=len(ctrl), exact_ocf=t3.stats(vec(arm + "_score"), ctrl, N, SEED + fold),
                      recall100_pct=t3.stats(100 * vec(arm + "_hits"), 100 * ref_hits, N, SEED + fold),
                      changes=int(np.sum(vec(arm + "_pred") != vec("exp70_pred")))) for arm in ARMS}


def evaluate(ctx, mouse, memo):
    f, ids = ctx["f"], ctx["ids"]
    path = OUT / f"f{f}_{mouse}.npz"
    if path.exists():
        with np.load(path) as z:
            return dict(z)
    raw, _ = mouse_raw(ctx, mouse)
    kernel = ctx["kernel"]
    smooth = (kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32)
    logits, report = likelihoods(np.stack([counts(day) for day in raw]), smooth, np.random.default_rng(SEED + 10 * f + int(mouse[-1])))
    with np.load(t3.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        frozen = z["revised"]
    with np.load(t3.EXP70 / f"f{f}_{mouse}.npz") as z:
        reference = {k: z[k] for k in ("truth", "pred", "score", "new")}
    truth = np.tile(ids, 3)
    np.testing.assert_array_equal(truth, reference["truth"])
    log_prior = np.log(np.maximum(frozen, 1e-30))
    result = {}
    t3.save_json(OUT / f"f{f}_{mouse}_groups.json", report)
    for arm in ARMS:
        post = frozen if arm == "exp70" else softmax(log_prior + ALPHA * logits[arm], axis=-1)
        pred = ids[(post @ ctx["utility"].T).argmax(-1).ravel()]
        hits = np.concatenate([t3.hit100(b) for b in post])
        scores = eval_ocf_closed_bank(pred, truth, ctx["pix"], memo, n_workers=4)
        assert scores.shape == (3 * N,)
        if arm == "exp70":
            np.testing.assert_array_equal(pred, reference["pred"])
            np.testing.assert_array_equal(hits, reference["new"])
            np.testing.assert_allclose(scores, reference["score"], atol=1e-4, rtol=0)
        result.update({arm + "_score": scores, arm + "_pred": pred, arm + "_hits": hits})
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **result)
    tmp.replace(path)
    return result


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    demo()
    start = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "REPORT.json"
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, alpha=ALPHA, seed=SEED,
                  groups=GROUPS, windows_10ms=WINDOWS,
                  protocol="Compare a Task 3 pooled-rate multinomial likelihood with a grouped gain mixture that relaxes between-group spike count variability via a Dirichlet-multinomial. Learn group membership from source within-glyph noise, and estimate a shared concentration by same-glyph repeat differences. Also test a random size-matched partition and only the gain correction. Train on repeats 1–3, score repeat 4 on three sessions across both mice and two folds, with fixed fusion into exp70.")
    for f in (0, 1):
        ctx = fold_context(f)
        local = OUT / f"pairs_f{f}.npz"
        seed = t3.RUNS / f"t3_conditioned_coactivity/pairs_f{f}.npz"
        fallback = t3.RUNS / f"t3_conditional_temporal_pattern/pairs_f{f}.npz"
        memo = ExactPairOCFMemo(next(p for p in (local, seed, fallback) if p.exists()))
        memo.path = local
        cells = []
        report["folds"][str(f)] = fold = {}
        for mouse in t3.MICE:
            cell = evaluate(ctx, mouse, memo)
            cells.append(cell)
            fold[mouse] = summarize([cell], f)
            print(f, mouse, {a: round(v["exact_ocf"]["delta_mean"], 4) for a, v in fold[mouse].items()}, flush=True)
            t3.save_json(path, report)
        fold["pooled"] = summarize(cells, f)
        t3.save_json(path, report)
    report["promotion_gate_pass"] = {arm: all(
        f["pooled"][arm]["exact_ocf"]["delta_mean"] >= 0.30 and f["pooled"][arm]["exact_ocf"]["z"] >= 2.5
        and f["pooled"][arm]["exact_ocf"]["candidate"] > f["pooled"]["shuffled_groups"]["exact_ocf"]["candidate"]
        for f in report["folds"].values()
    ) for arm in ("group_rate", "group_correction")}
    report["wall_s"] = time.monotonic() - start
    t3.save_json(path, report)


if __name__ == "__main__":
    main()
