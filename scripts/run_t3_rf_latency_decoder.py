"""Task 3 encoding and decoding with neuron-specific spatial filters and latency."""
import json
import time

import numpy as np
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter
from scipy.special import softmax

from scripts import run_t3_stroke_map as t3
from scripts.run_exp166_t3_hungarian import fold_context, mouse_raw
from siclink.exp28_krr_assign.baseline import load_block
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths


OUT = t3.RUNS / "t3_rf_latency_decoder"
N = 2408
STARTS = np.arange(2, 10)  # 20–90 ms after the stimulus transition
EARLY_BINS, LATE_BINS = 6, 8
RF_RIDGE = 0.08
RELIABILITY_FLOOR = 0.035
LATENCY_SHRINK = 0.003
FUSION = 0.10
STANDALONE_TAU = 0.36
SEED = 21803
ARMS = ("exp70", "rf_latency_only", "rf_shared", "rf_shuffled", "rf_latency")


def image_design(pictures):
    """Local coarse luminance, signed center–surround and vertical/horizontal edges."""
    ink = pictures.astype(np.float32).reshape(-1, 16, 4, 16, 4).mean((2, 4)) / 255
    fine = gaussian_filter(ink, (0, 0.65, 0.65), mode="nearest")
    coarse = gaussian_filter(ink, (0, 1.5, 1.5), mode="nearest")
    dy, dx = np.gradient(fine, axis=(1, 2))
    maps = np.stack([coarse, fine - coarse, np.abs(dy), np.abs(dx)], axis=1)
    maps -= maps.mean(0, keepdims=True)
    scale = np.maximum(np.sqrt(np.mean(maps ** 2, axis=(0, 2, 3), keepdims=True)), .025)
    return (maps / scale).reshape(len(ink), -1)


def ridge(design, target):
    """Ridge jointly solves independent neuron and response-phase regressions."""
    normal = design.T @ design
    normal.flat[::len(normal) + 1] += RF_RIDGE * len(design)
    return solve(normal, design.T @ target, assume_a="pos", check_finite=False)


def latency_grid(training):
    views = []
    for day in training:
        raw = day[:, :3]
        prefix = np.pad(np.cumsum(raw, axis=-1, dtype=np.float32), ((0, 0), (0, 0), (0, 0), (1, 0)))
        early = 2 * np.sqrt(prefix[..., STARTS + EARLY_BINS] - prefix[..., STARTS] + 0.375)
        views.append(early - early.mean((0, 1), keepdims=True))
    return np.stack(views)


def select_latency(training, design, rng):
    """Fit spatial tuning on inner glyphs/repeats 1–2, score on other glyphs/repeat 3."""
    grid = latency_grid(training)
    n, n_unit, n_starts = grid.shape[1], grid.shape[-2], grid.shape[-1]
    source = grid[:, :, :-1].mean((0, 2)).reshape(n, -1)
    valid = grid[:, :, -1].mean(0).reshape(n, -1)
    pred = np.empty_like(valid)
    blocks = np.array_split(rng.permutation(n), 3)
    for holdout in blocks:
        train = np.setdiff1d(np.arange(n), holdout)
        mu_x, mu_y = design[train].mean(0), source[train].mean(0)
        w = ridge(design[train] - mu_x, source[train] - mu_y)
        pred[holdout] = (design[holdout] - mu_x) @ w + mu_y
    pred -= pred.mean(0)
    valid -= valid.mean(0)
    denom = np.maximum(np.linalg.norm(pred, axis=0) * np.linalg.norm(valid, axis=0), 1e-6)
    quality = ((pred * valid).sum(0) / denom).reshape(n_unit, n_starts)
    shared = int(np.argmax(quality.mean(0)))
    penalized = quality - LATENCY_SHRINK * np.abs(STARTS - STARTS[shared])
    personal = penalized.argmax(1)
    # Fall back to the population window where cross-validated RF prediction is weak.
    personal[quality.max(1) < RELIABILITY_FLOOR] = shared
    return shared, personal, quality


def responses(raw, start):
    """Per-neuron onset and sustained counts after the learned 10 ms-bin delay."""
    left = np.column_stack([start, start + EARLY_BINS])
    right = left + np.array([EARLY_BINS, LATE_BINS])
    prefix = np.pad(np.cumsum(raw, axis=-1, dtype=np.float32), ((0, 0), (0, 0), (0, 0), (1, 0)))
    count = np.take_along_axis(prefix, right[None, None], axis=-1) - np.take_along_axis(prefix, left[None, None], axis=-1)
    return (2 * np.sqrt(count + 0.375)).reshape(len(raw), raw.shape[1], -1)


def decode_evidence(raw_days, design, starts, fit_repeats=3):
    """Fit an image-to-spike-rate filter bank and score single trials with matched residual precision."""
    x = np.stack([responses(day, starts) for day in raw_days])
    train = x[:, :, :fit_repeats]
    day_centers = train.mean((1, 2))
    day_templates = train.mean(2)
    target = (day_templates - day_centers[:, None]).mean(0)
    spatial_filter = ridge(design, target)
    rf_prediction = design @ spatial_filter
    residual = (train - day_templates[:, :, None]).reshape(-1, train.shape[-1])
    cov = residual.T @ residual / (len(residual) * ((fit_repeats - 1) / fit_repeats))
    variance = np.diag(cov)
    cov = 0.5 * cov + np.diag(0.5 * variance + max(float(np.median(variance)) * 0.04, 0.005))
    precision_templates = solve(cov, rf_prediction.T, assume_a="pos").T
    norm = (precision_templates * rf_prediction).sum(1) / 2
    value = (x[:, :, fit_repeats] - day_centers[:, None]) @ precision_templates.T - norm
    value -= value.mean(-1, keepdims=True)
    value /= np.maximum(value.std(-1, keepdims=True), 1e-5)
    assert np.isfinite(value).all()
    return value, spatial_filter


def demo():
    paths = load_paths()
    demo_path = paths.demo
    entry = next(e for e in json.loads((demo_path / "catalog.json").read_text())["blocks"] if e.get("task") == "task1")
    raw = load_block(demo_path / entry["path"], entry["n_units"], [(i, i + 1) for i in range(25)])["X"]
    images = np.load(demo_path / "train/pictures.npz")["images"]
    count = min(len(images), len(raw) // 4, 5)
    design = image_design(images[:count])
    x = raw[:4 * count].reshape(count, 4, entry["n_units"], 25)
    shared, personal, _ = select_latency([x], design, np.random.default_rng(SEED))
    assert shared in range(len(STARTS)) and personal.shape == (entry["n_units"],)
    scores, coef = decode_evidence([x], design, STARTS[personal])
    assert scores.shape == (1, count, count) and coef.shape == (design.shape[1], 2 * entry["n_units"])
    # Onset offsets control both phase windows for each unit independently.
    impulses = np.zeros((1, 1, 2, 25), dtype=np.float32)
    impulses[0, 0, 0, 3] = 1
    impulses[0, 0, 1, 9] = 1
    observed = responses(impulses, np.array([3, 4])).reshape(2, 2)
    assert observed[0, 0] > observed[0, 1] and observed[1, 0] > observed[1, 1]


def score_cell(ctx, mouse, memo):
    f, ids = ctx["f"], ctx["ids"]
    path = OUT / f"f{f}_{mouse}.npz"
    result = {}
    if path.exists():
        with np.load(path) as z:
            result = dict(z)
        if all(arm + "_score" in result for arm in ARMS):
            return result
    raw, _ = mouse_raw(ctx, mouse)
    design = image_design(ctx["pix"][ids])
    rng = np.random.default_rng(SEED + 10 * f + int(mouse[-1]))
    shared, latency, quality = select_latency(raw, design, rng)
    onset = STARTS[latency]
    real, filters = decode_evidence(raw, design, onset)
    pooled, _ = decode_evidence(raw, design, np.full(len(latency), STARTS[shared]))
    permuted_onset = rng.permutation(onset)
    shuffle, _ = decode_evidence(raw, design, permuted_onset)
    if "onset" not in result:
        result.update(onset=onset, population_start=np.array(STARTS[shared]), inner_rf_r=quality[np.arange(len(latency)), latency],
                      spatial_filters=filters, onset_grid_quality=quality, ids=ids)
    with np.load(t3.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        frozen = z["revised"]
    with np.load(t3.EXP70 / f"f{f}_{mouse}.npz") as z:
        reference = {k: z[k] for k in ("truth", "pred", "score", "new")}
    truth = np.tile(ids, 3)
    np.testing.assert_array_equal(truth, reference["truth"])
    log_base = np.log(np.maximum(frozen, 1e-30))
    scores = {"rf_latency_only": real / STANDALONE_TAU, "rf_shared": log_base + FUSION * pooled,
              "rf_shuffled": log_base + FUSION * shuffle, "rf_latency": log_base + FUSION * real}
    for arm in ARMS:
        if arm + "_score" in result:
            continue
        post = frozen if arm == "exp70" else softmax(scores[arm], axis=-1)
        pred = ids[(post @ ctx["utility"].T).argmax(-1).ravel()]
        hit = np.concatenate([t3.hit100(block) for block in post])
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
        print(f, mouse, arm, "OCF", round(float(exact.mean()), 4), "recall@100", round(float(hit.mean() * 100), 3), flush=True)
    return result


def summarize(cells, f):
    def vec(key):
        return np.concatenate([d[key] for d in cells])

    ctrl = vec("exp70_score")
    return {arm: dict(rows=len(ctrl), exact_ocf=t3.stats(vec(arm + "_score"), ctrl, N, SEED + f),
                      recall100_pct=t3.stats(100 * vec(arm + "_hit"), 100 * vec("exp70_hit"), N, SEED + f),
                      changed=int(np.sum(vec(arm + "_pred") != vec("exp70_pred")))) for arm in ARMS}


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    demo()
    began = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    path = OUT / "REPORT.json"
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, fusion=FUSION, seed=SEED,
                  onset_grid_ms=(10 * STARTS).tolist(), early_duration_ms=10 * EARLY_BINS, late_duration_ms=10 * LATE_BINS,
                  rf_ridge=RF_RIDGE, standalone_temperature=STANDALONE_TAU,
                  protocol="Ridge on local luminance, center-surround and oriented gradient maps predicts each neuron's early and sustained responses. Select neuron-specific response windows through held-out glyphs and the third source repeat, fit on repeats 1–3, then decode repeat 4. Measure standalone exact OCF and recall, fusion into exp70, same population latency for all units, and shuffled neuron-to-window assignments. All arms retain the same canonical glyph bank and expected-OCF decoder.")
    for f in (0, 1):
        ctx = fold_context(f)
        local = OUT / f"pairs_f{f}.npz"
        seed = t3.RUNS / f"t3_population_gain/pairs_f{f}.npz"
        memo = ExactPairOCFMemo(local if local.exists() else seed)
        memo.path = local
        cells = []
        report["folds"][str(f)] = fold = {}
        for mouse in t3.MICE:
            data = score_cell(ctx, mouse, memo)
            cells.append(data)
            fold[mouse] = dict(arms=summarize([data], f), population_start_ms=10 * int(data["population_start"]),
                               personalized_units=int(np.sum(data["onset"] != data["population_start"])),
                               inner_rf_r_median=float(np.median(data["inner_rf_r"])),
                               units=len(data["onset"]))
            t3.save_json(path, report)
        fold["pooled"] = summarize(cells, f)
        t3.save_json(path, report)
    report["promotion_gate_pass"] = all(
        fold["pooled"]["rf_latency"]["exact_ocf"]["delta_mean"] >= .30
        and fold["pooled"]["rf_latency"]["exact_ocf"]["z"] >= 2.5
        and fold["pooled"]["rf_latency"]["exact_ocf"]["candidate"] > fold["pooled"]["rf_shuffled"]["exact_ocf"]["candidate"]
        for fold in report["folds"].values()
    )
    report["wall_s"] = time.monotonic() - began
    t3.save_json(path, report)


if __name__ == "__main__":
    main()
