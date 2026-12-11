"""Evaluate mouse-specific spatial reliability weighting of the existing T3 stroke model."""
import json

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.special import softmax
from torch.nn import functional as F

from scripts import run_t3_stroke_map as prior
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

OUT = prior.RUNS / "t3_stroke_map_spatial"
ARMS = ("uniform", "learned", "shuffled")
SEED = 20603
SIDE = 8
UPPER_MIN_DIFF = 16


def predict_maps(net, inputs, day):
    with torch.no_grad():
        return net(torch.from_numpy(inputs), torch.full((len(inputs),), day)).numpy()


def residual_corr(pred, target, controls):
    covariates = np.column_stack([np.ones(len(target)), *controls])
    values = np.column_stack([pred, target])
    residual = values - covariates @ np.linalg.lstsq(covariates, values, rcond=None)[0]
    a, b = residual.T
    return float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))


def patch_reliability(predictions, targets, density):
    # Orientations are scored after accounting for global and local ink density.
    # The ink channel itself is scored after accounting for global density.
    reliability = np.empty((5, SIDE * SIDE))
    for channel in range(5):
        for cell in range(SIDE * SIDE):
            i = channel * SIDE * SIDE + cell
            controls = [density, targets[:, 4 * SIDE * SIDE + cell]] if channel < 4 else [density]
            r = residual_corr(predictions[:, i], targets[:, i], controls)
            reliability[channel, cell] = max(r, 0) ** 2
    return reliability.mean(0).reshape(SIDE, SIDE)


def spatial_weights(reliability):
    smooth = gaussian_filter(reliability, sigma=1.0, mode="reflect")
    relative = smooth / max(float(smooth.mean()), 1e-8)
    weight = np.clip(.5 + .5 * relative, .5, 1.5)
    return (weight / weight.mean()).astype(np.float32)


def shuffled_weights(weights, rng):
    blocks = weights.reshape(4, 2, 4, 2).transpose(0, 2, 1, 3).reshape(16, 2, 2)
    permuted = blocks[rng.permutation(16)].reshape(4, 4, 2, 2)
    return permuted.transpose(0, 2, 1, 3).reshape(8, 8)


def posterior(pred, gallery, weights):
    sqrt_weight = np.sqrt(np.tile(weights.ravel(), 5))
    estimate = F.normalize(torch.from_numpy(pred * sqrt_weight))
    candidates = F.normalize(torch.from_numpy(gallery * sqrt_weight))
    scores = (estimate @ candidates.T).numpy()
    centered = scores - scores.mean(1, keepdims=True)
    return softmax(prior.STROKE_LOGIT_SCALE * centered / np.maximum(centered.std(1, keepdims=True), .01), axis=1)


def learn_weights(fold, mouse, train, maps, density, directory):
    path = directory / "weights.json"
    if path.exists():
        return json.loads(path.read_text())
    features = [prior.neural_features(x).astype(np.float32) for x in train]
    target = np.tile(maps, (len(train), 1))
    density = np.tile(density, len(train))
    diagnostics = []
    for hold in range(3):
        pieces, queries = [], []
        for session in features:
            fit = np.delete(session, hold, axis=1)
            mean = fit.mean((0, 1))
            std = np.maximum(fit.std((0, 1)), .12)
            pieces.append((fit - mean) / std)
            queries.append((session[:, hold] - mean) / std)
        seed = SEED + 100 * fold + 10 * int(mouse[-1]) + hold
        net, losses = prior.fit(pieces, maps, seed, prior.EPOCHS, directory / f"inner_repeat{hold+1}.pt")
        assert losses[-1] < losses[0]
        pred = np.concatenate([predict_maps(net, x, s) for s, x in enumerate(queries)])
        diagnostics.append(patch_reliability(pred, target, density))
    learned = spatial_weights(np.mean(diagnostics, axis=0))
    rng = np.random.default_rng(SEED + 100 * fold + int(mouse[-1]))
    shuffled = shuffled_weights(learned, rng)
    result = dict(
        inner_patch_reliability=np.asarray(diagnostics).tolist(),
        uniform=np.ones_like(learned).tolist(), learned=learned.tolist(), shuffled=shuffled.tolist(),
    )
    prior.save_json(path, result)
    print(f"f{fold} {mouse} upper weights", learned[:2].mean(), "range", learned.min(), learned.max(), flush=True)
    return result


def upper_case(shipped, bank, upper_end):
    leading = np.argpartition(shipped, -2, axis=1)[:, -2:]
    diff = bank[leading[:, 0]] != bank[leading[:, 1]]
    count = diff.sum((1, 2))
    top = diff[:, :upper_end].sum((1, 2))
    share = np.divide(top, count, out=np.zeros(len(count), dtype=np.float64), where=count > 0)
    return (count >= UPPER_MIN_DIFF) & (2 * top >= count), share


def upper_edge_decile(ctx, bank, upper_end):
    """Exploratory broader slice with selection based on exp70 predictions alone."""
    f = ctx["f"]
    with np.load(prior.BASE_CACHE / f"revised_f{f}_mice2.npz") as data:
        shares = np.concatenate([upper_case(p, bank, upper_end)[1] for p in data["revised"]])
    indices = np.argsort(-shares, kind="stable")[:len(shares) // 10]
    mask = np.zeros(len(shares), dtype=bool)
    mask[indices] = True
    return mask, float(shares[indices[-1]])


def evaluate(ctx, mouse, maps, bank, upper_end, memo):
    f, ids = ctx["f"], ctx["ids"]
    directory = OUT / f"f{f}_{mouse}"
    directory.mkdir(exist_ok=True)
    checkpoint = directory / "outer.npz"
    if checkpoint.exists():
        with np.load(checkpoint) as data:
            return dict(data)
    raw, train = prior.mouse_raw(ctx, mouse)
    _, query = prior.spike_inputs(train, raw)
    assert len(query) == 3 and all(x.shape[:2] == (2408, 3) for x in train)
    weights = learn_weights(f, mouse, train, maps, bank.mean((1, 2)), directory)
    original = prior.OUT / f"model_f{f}_{mouse}.pt"
    blob = torch.load(original, map_location="cpu", weights_only=True)
    net = prior.StrokeMap(query[0].shape[1])
    net.load_state_dict(blob["model"])
    net.eval()
    with np.load(prior.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as data:
        frozen = data["revised"]
    with np.load(prior.EXP70 / f"f{f}_{mouse}.npz") as data:
        baseline = {k: data[k] for k in ("pred", "score", "truth", "new")}
    assert frozen.shape == (3, 2408, 2408)
    np.testing.assert_array_equal(baseline["truth"], np.tile(ids, 3))
    records = {}

    def add(key, values):
        records.setdefault(key, []).append(values)

    for day, (x, ship) in enumerate(zip(query, frozen)):
        estimates = predict_maps(net, x, day)
        add("upper_edge", upper_case(ship, bank, upper_end)[0])
        add("old_pred", ids[(ship @ ctx["utility"].T).argmax(1)])
        add("old_hit", prior.hit100(ship))
        for arm in ARMS:
            stroke = posterior(estimates, maps, np.asarray(weights[arm], dtype=np.float32))
            joint = (1 - prior.FUSION_WEIGHT) * ship + prior.FUSION_WEIGHT * stroke
            add(f"{arm}_stroke_hit", prior.hit100(stroke))
            add(f"{arm}_fused_hit", prior.hit100(joint))
            add(f"{arm}_pred", ids[(joint @ ctx["utility"].T).argmax(1)])

    result = {k: np.concatenate(v) for k, v in records.items()}
    np.testing.assert_array_equal(result["old_hit"], baseline["new"])
    np.testing.assert_array_equal(result["old_pred"], baseline["pred"])
    result["old_score"] = eval_ocf_closed_bank(result["old_pred"], baseline["truth"], ctx["pix"], memo, n_workers=4)
    np.testing.assert_allclose(result["old_score"], baseline["score"], atol=1e-4, rtol=0)
    for arm in ARMS:
        result[f"{arm}_score"] = eval_ocf_closed_bank(result[f"{arm}_pred"], baseline["truth"], ctx["pix"], memo, n_workers=4)
        assert result[f"{arm}_score"].shape == (7224,)
    with np.load(prior.OUT / f"f{f}_{mouse}.npz") as data:
        for new, old in (("uniform_pred", "fused_pred"), ("uniform_stroke_hit", "stroke_hit"), ("uniform_fused_hit", "fused_hit")):
            np.testing.assert_array_equal(result[new], data[old])
        np.testing.assert_allclose(result["uniform_score"], data["fused_score"], atol=1e-4, rtol=0)
    tmp = checkpoint.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **result)
    tmp.replace(checkpoint)
    return result


def pair_subset(candidate, baseline, keep, seed):
    c = candidate.reshape(-1, 2408)
    b = baseline.reshape(-1, 2408)
    k = keep.reshape(-1, 2408)
    group_n = k.sum(0)
    have = group_n > 0
    # Resample glyph clusters and preserve each cluster's number of selected queries.
    per_glyph = ((c-b)*k).sum(0)[have]
    counts = group_n[have]
    rng = np.random.default_rng(seed)
    ix = rng.integers(len(counts), size=(2000, len(counts)))
    bootstrap = per_glyph[ix].sum(1) / counts[ix].sum(1)
    delta = float((candidate[keep] - baseline[keep]).mean(dtype=np.float64))
    se = float(bootstrap.std(ddof=1))
    return dict(control=float(baseline[keep].mean(dtype=np.float64)), candidate=float(candidate[keep].mean(dtype=np.float64)),
                delta_mean=delta, z=delta/max(se, 1e-12), ci95=np.quantile(bootstrap, [.025, .975]).tolist())


def summarize(rows, seed, upper_only=False):
    def read(k):
        return np.concatenate([r[k] for r in rows])
    old_hit = read("old_hit")
    missed = ~old_hit
    keep = read("upper_edge") if upper_only else np.ones(len(old_hit), dtype=bool)
    count = int(keep.sum())
    misses = int((missed & keep).sum())
    out = dict(rows=count, exp70_misses=misses, arms={})
    if count == 0:
        return out
    for arm in ARMS:
        raw = read(f"{arm}_stroke_hit")
        fused = read(f"{arm}_fused_hit")
        recovered = int((missed & keep & raw).sum())
        ocf = read(f"{arm}_score")
        out["arms"][arm] = dict(
            outside_recovered=recovered, outside_recovered_pct=100 * recovered / misses if misses else None,
            raw_recall100_pct=100 * float(raw[keep].mean()),
            exp70_recall100_pct=100 * float(old_hit[keep].mean()), fused_recall100_pct=100 * float(fused[keep].mean()),
            fused_new_hits=int((missed & keep & fused).sum()),
            fused_lost_hits=int((old_hit & keep & ~fused).sum()),
            exact_ocf_vs_exp70=pair_subset(ocf, read("old_score"), keep, seed),
            exact_ocf_vs_uniform=pair_subset(ocf, read("uniform_score"), keep, seed),
        )
    return out


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    prior.demo_smoke()
    OUT.mkdir(exist_ok=True, parents=True)
    report = dict(
        ALLOW_KAGGLE_SUBMIT=False, fusion_weight=prior.FUSION_WEIGHT, epochs=prior.EPOCHS, seed=SEED, folds={},
        protocol="Freeze outer stroke checkpoints, exp70 posteriors, and fusion. Spatial weights learned per mouse and fold with three inner rotations, each fitting on two of the first three repeats. Average squared positive partial correlations over channels and rotations, smooth by one cell, shrink halfway to uniform and clip. Shuffled control permutes 2×2 tiles preserving the histogram. Exact OCF uses original gallery images. Mouse 2 upper edge defined without labels from exp70's two highest-posterior glyph images: at least 16 differing pixels, with half or more inside the top quarter of the gallery's vertical ink span.",
    )
    path = OUT / "REPORT.json"
    for fold in (0, 1):
        ctx = prior.fold_context(fold)
        pix = ctx["pix"][ctx["ids"]]
        bank = pix >= 128
        present = np.flatnonzero(bank.any(axis=(0, 2)))
        upper_end = int(present[0] + np.ceil((present[-1] - present[0] + 1) / 4))
        maps = prior.components(pix).astype(np.float32)
        local = OUT / f"pairs_f{fold}.npz"
        memo = ExactPairOCFMemo(local if local.exists() else prior.OUT / f"pairs_f{fold}.npz")
        memo.path = local
        rows = []
        r = {"upper_edge_exclusive_end_px": upper_end}
        report["folds"][str(fold)] = r
        for mouse in prior.MICE:
            result = evaluate(ctx, mouse, maps, bank, upper_end, memo)
            rows.append(result)
            r[mouse] = summarize([result], SEED + fold)
            print(f"finished f{fold} {mouse}", flush=True)
            prior.save_json(path, report)
        r["pooled"] = summarize(rows, SEED + fold)
        r["mice2_upper_edge"] = summarize([rows[1]], SEED + fold, upper_only=True)
        mask, threshold = upper_edge_decile(ctx, bank, upper_end)
        r["mice2_upper_edge_decile_exploratory"] = summarize(
            [dict(rows[1], upper_edge=mask)], SEED + fold, upper_only=True
        ) | {"minimum_upper_edge_share": threshold}
        print(f"pooled f{fold}", r["pooled"], "mice2 upper edge", r["mice2_upper_edge"], flush=True)
        prior.save_json(path, report)
    report["promotion_gate_pass"] = all(
        f["pooled"]["arms"]["learned"]["exact_ocf_vs_exp70"]["delta_mean"] >= .30
        and f["pooled"]["arms"]["learned"]["exact_ocf_vs_exp70"]["z"] >= 2.5
        and f["pooled"]["arms"]["learned"]["exact_ocf_vs_uniform"]["delta_mean"] > 0
        and f["pooled"]["arms"]["learned"]["exact_ocf_vs_exp70"]["delta_mean"] > f["pooled"]["arms"]["shuffled"]["exact_ocf_vs_exp70"]["delta_mean"]
        for f in report["folds"].values()
    )
    prior.save_json(path, report)


if __name__ == "__main__":
    main()
