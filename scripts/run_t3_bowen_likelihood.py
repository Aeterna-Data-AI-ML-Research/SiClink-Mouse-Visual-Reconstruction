"""Isolate Bowen's error-aware Gaussian likelihood with the repository RF encoder."""
import argparse
import json

import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp

from scripts.run_exp166_t3_hungarian import CACHE, EXP70, fold_context, stats
from scripts.run_t3_rf_latency_decoder import image_design, ridge
from scripts.run_t3_stroke_map import MICE, hit100, save_json
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

BIN_MS = 42
START_MS = 40
TEMP = 2.0
KAPPA = 1.0  # Bowen does not disclose the Task 3 value. Fix at Task 1's value.
SEED = 27303
ROUNDS = 30
ARMS = ("calibrated", "noise_only")
EB_GRID = [(enc, own, 1 - enc - own) for enc in (.0, .15, .30, .50, .75, 1.)
           for own in (.0, .15, .30, .50, .75, 1.) if enc + own <= 1]
OUT = load_paths().runs / "bowen_calibrated"


def count_trials(path, units, expected_glyphs, repeats=4):
    """Photodiode-aligned half-open bins, in the shipped repeat ordering."""
    with np.load(path) as block:
        pointer, times, unit = (block[k] for k in ("trial_ptr", "spike_samples", "unit_index"))
        target, sample_ids = (block[k] for k in ("target", "sample_ids"))
    order = np.lexsort((sample_ids.astype(str), target))
    np.testing.assert_array_equal(target[order], np.repeat(np.arange(expected_glyphs), repeats))
    trial = np.repeat(np.arange(len(target), dtype=np.int32), np.diff(pointer))
    bin_id = (times.astype(np.int32) - START_MS * 30) // (BIN_MS * 30)
    use = (bin_id >= 0) & (bin_id < 5)
    index = (trial[use] * units + unit[use]) * 5 + bin_id[use]
    counts = np.bincount(index, minlength=len(target) * units * 5).reshape(len(target), -1)
    return np.sqrt(counts[order].astype(np.float32) + .375).reshape(expected_glyphs, repeats, -1)


def noise(samples):
    n_repeats = samples.shape[2]
    residual = (samples - samples.mean(2, keepdims=True)).reshape(-1, samples.shape[-1])
    return (residual.T @ residual) / (len(residual) * (1 - 1 / n_repeats))


def encode(design, templates, training):
    """Same repository RF ridge features, with one fit per session."""
    x = design[training]
    mu = x.mean(0)
    y = templates[:, training].transpose(1, 0, 2).reshape(len(x), -1)
    offset = y.mean(0)
    pred = (design - mu) @ ridge(x - mu, y - offset) + offset
    return pred.reshape(len(design), len(templates), templates.shape[-1]).transpose(1, 0, 2)


def other_days(empirical):
    return (empirical.sum(0, keepdims=True) - empirical) / (len(empirical) - 1)


def blend(encoder, empirical, weights):
    return weights[0] * encoder + weights[1] * empirical + weights[2] * other_days(empirical)


def fit(data, design, hold):
    # Fit normalization with repeats 1–2, and keep those units for calibration
    # and final inference. Repeat 4 never enters the fit.
    inner = data[:, :, :2]
    center = inner.mean((1, 2), keepdims=True)
    scale = inner.std((1, 2), keepdims=True).clip(.05)
    x = (data - center) / scale
    empirical = x[:, :, :2].mean(2)
    train = np.setdiff1d(np.arange(design.shape[0]), hold)
    proxy = encode(design, empirical, train)
    s = noise(x[:, :, :2])
    regularized = .70 * s + np.diag(.30 * np.diag(s) + .005)
    template = proxy[:, train].reshape(-1, x.shape[-1])
    template -= template.mean(0)
    _, basis = eigh(template.T @ template / len(template), regularized)
    proxy, empirical = proxy @ basis, empirical @ basis
    query = x[:, hold, 2] @ basis
    ref = proxy[:, hold]
    ref_mu, query_mu = ref.mean((0, 1)), query.mean((0, 1))
    ref_diff, query_diff = ref - ref_mu, query - query_mu
    slope = ((ref_diff * query_diff).mean((0, 1))
             / (np.square(ref_diff).mean((0, 1)) + 1e-6)).clip(0, 3)
    intercept = query_mu - slope * ref_mu
    error = query - (intercept + slope * ref)
    inner_v = np.sum(basis * (s @ basis), axis=0)
    model_error = (np.square(error).mean((0, 1)) - inner_v).clip(0)
    var = (inner_v + KAPPA * model_error).clip(.05)
    # Pick EB coefficients on inner labelled repeats under the same precision
    # used at decoding. Choose one shared weight vector for both likelihood arms.
    weights = min(EB_GRID, key=lambda w: float(np.mean(
        np.square(query - blend(intercept + slope * proxy, empirical, w)[:, hold]) / var)))
    final_emp = x[:, :, :3].mean(2)
    final_encoder = encode(design, final_emp, np.arange(design.shape[0])) @ basis
    final_emp = final_emp @ basis
    final_s = noise(x[:, :, :3])
    v = np.sum(basis * (final_s @ basis), axis=0).clip(.05)
    params = dict(weights=list(weights), slope_median=float(np.median(slope)),
                  model_error_to_noise_median=float(np.median(model_error / v)),
                  proxy_glyphs=len(hold))
    models = dict(calibrated=(blend(intercept + slope * final_encoder, final_emp, weights), v + KAPPA * model_error),
                  noise_only=(blend(final_encoder, final_emp, weights), v))
    return x[:, :, 3] @ basis, models, params


def posterior(logits):
    log_p = logits / TEMP
    for _ in range(ROUNDS):
        log_p -= logsumexp(log_p, axis=1, keepdims=True)
        log_p -= logsumexp(log_p, axis=0, keepdims=True)
    log_p -= logsumexp(log_p, axis=1, keepdims=True)
    return np.exp(log_p)


def decode(query, templates, variance, utility):
    weighted = templates / variance
    logits = query @ weighted.T - .5 * (templates * weighted).sum(1)
    p = posterior(logits)
    return (p @ utility.T).argmax(1), hit100(p), p.argmax(1) == np.arange(len(p))


def atomic(path, **values):
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(partial, **values)
    partial.replace(path)


def demo(paths):
    pixels = np.load(paths.demo / "train/pictures.npz")["images"]
    # Check the real demo loader, then exercise repeat isolation on a compact fixture.
    entry = next(e for e in json.loads((paths.demo / "catalog.json").read_text())["blocks"]
                 if e["path"] == "train/mice1/session1.npz")
    observed = count_trials(paths.demo / entry["path"], entry["n_units"], entry["n_samples"], repeats=1)
    assert observed.shape == (entry["n_samples"], 1, 5 * entry["n_units"])
    assert entry["n_samples"] <= len(pixels)
    assert np.isfinite(observed).all()
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(3, 108, 4, 8)).astype("f")
    design = rng.normal(size=(108, 6)).astype("f")
    q, models, _ = fit(x, design, np.arange(16))
    x[:, :, 3] += 3
    _, refit, _ = fit(x, design, np.arange(16))
    for arm in ARMS:
        np.testing.assert_array_equal(models[arm][0], refit[arm][0])
        np.testing.assert_array_equal(models[arm][1], refit[arm][1])
    mean, var = models["calibrated"]
    pred, hit, top1 = decode(q[0], mean[0], var, np.eye(108, dtype="f"))
    assert pred.shape == hit.shape == top1.shape == (108,)


def cell(ctx, mouse, workers):
    f, n, ids = ctx["f"], ctx["n"], ctx["ids"]
    stem = f"f{f}_{mouse}"
    with np.load(EXP70 / f"{stem}.npz") as z:
        control = {k: z[k] for k in ("truth", "pred", "score", "new")}
    np.testing.assert_array_equal(control["truth"], np.tile(ids, 3))
    with np.load(CACHE / f"revised_{stem}.npz") as z:
        shipped = z["revised"]
    np.testing.assert_array_equal(ids[(shipped @ ctx["utility"].T).argmax(2).ravel()], control["pred"])
    new = np.concatenate([hit100(p) for p in shipped])
    np.testing.assert_array_equal(new, control["new"])
    top1 = (shipped.argmax(2) == np.arange(n)).ravel()
    del shipped

    predictions = OUT / f"{stem}_pred.npz"
    if not predictions.exists():
        entries = [next(e for e in ctx["blocks"] if e["split"] == "train" and
                   (e["mouse"], e["session"]) == (mouse, day)) for day in ctx["sp"].train_sessions]
        x = np.stack([count_trials(ctx["root"] / e["path"], e["n_units"], 2748)[ids] for e in entries])
        bank = ctx["gray"][ids]
        design = image_design(bank)
        hold = np.random.default_rng(SEED + f).choice(n, 340, replace=False)
        query, models, params = fit(x, design, hold)
        values = {}
        for name, (mean, var) in models.items():
            for day in range(3):
                index, hit, top = decode(query[day], mean[day], var, ctx["utility"])
                values[f"{name}_{day}_pred"] = ids[index]
                values[f"{name}_{day}_hit"] = hit
                values[f"{name}_{day}_top1"] = top
        atomic(predictions, metadata=np.asarray(json.dumps(params)), **values)
        print(stem, "prediction checkpoint", params, flush=True)

    memo_path = OUT / f"pairs_{stem}.npz"
    seed_memo = OUT.parent / "t3_grayscale_mbr" / f"pairs_f{f}.npz"
    memo = ExactPairOCFMemo(memo_path if memo_path.exists() else seed_memo)
    memo.path = memo_path
    results = dict(control=control["score"], control_hit=new, control_top1=top1)
    with np.load(predictions) as z:
        params = json.loads(str(z["metadata"]))
        for arm in ARMS:
            for key in ("pred", "hit", "top1"):
                results[f"{arm}_{key}"] = np.concatenate([z[f"{arm}_{day}_{key}"] for day in range(3)])
            scores = []
            for day in range(3):
                checkpoint = OUT / f"{stem}_{arm}_s{day}.npz"
                if checkpoint.exists():
                    with np.load(checkpoint) as saved:
                        value = saved["score"]
                else:
                    rows = slice(day * n, (day + 1) * n)
                    picks, old = results[f"{arm}_pred"][rows], control["pred"][rows]
                    value = control["score"][rows].copy()
                    changed = picks != old
                    value[changed] = eval_ocf_closed_bank(picks[changed], ids[changed], ctx["pix"],
                                                          memo, n_workers=workers)
                    atomic(checkpoint, score=value)
                scores.append(value)
                print(stem, arm, day, float(value.mean()), flush=True)
            results[f"{arm}_score"] = np.concatenate(scores)
    assert all(len(a) == 7224 and np.isfinite(a).all() for a in results.values())
    return results, params


def summarize(data, fold):
    n = 2408
    ctrl = data["control"]
    out = {"rows": len(ctrl)}
    for arm in ARMS:
        out[arm] = dict(exact_ocf=stats(data[f"{arm}_score"], ctrl, n, SEED + fold),
                        recall100_pct=stats(100 * data[f"{arm}_hit"], 100 * data["control_hit"], n, SEED + fold),
                        top1_pct=stats(100 * data[f"{arm}_top1"], 100 * data["control_top1"], n, SEED + fold))
    out["calibration_vs_noise_only"] = stats(data["calibrated_score"], data["noise_only_score"], n, SEED + fold)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, choices=(0, 1), required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    paths = load_paths()
    OUT.mkdir(exist_ok=True, parents=True)
    demo(paths)
    f = args.fold
    ctx = fold_context(f)
    ctx["gray"] = np.load(paths.official / "train/pictures.npz")["images"]
    report = dict(ALLOW_KAGGLE_SUBMIT=False, fold=f, seed=SEED, start_ms=START_MS, bin_ms=BIN_MS,
                  bins=5, sinkhorn_temperature=TEMP, sinkhorn_iterations=ROUNDS, model_error_kappa=KAPPA,
                  trial_pooling="single held-out fourth repeat; three sessions per fold",
                  encoder="repository grayscale RF ridge fit per session; isolates likelihood, no Bowen CNN stack",
                  calibration="340 seen glyphs held out of the proxy encoder, repeat 3 held out of proxy templates; fit slopes and model-error variance, select EB weights inside each cell",
                  rendering="fixed exp70 binary training bank and corrected utility, PNG-parity exact OCF",
                  mice={})
    cells = []
    for mouse in MICE:
        values, params = cell(ctx, mouse, args.workers)
        report["mice"][mouse] = dict(**summarize(values, f), calibration=params)
        cells.append(values)
        save_json(OUT / f"task3_f{f}.json", report)
    combined = {k: np.concatenate([data[k] for data in cells]) for k in cells[0]}
    assert len(combined["control"]) == 14448
    report["pooled"] = summarize(combined, f)
    save_json(OUT / f"task3_f{f}.json", report)
    print(json.dumps(report["pooled"]), flush=True)


if __name__ == "__main__":
    main()
