"""Learn an exact-OCF residual for Task 3 joint candidates on inner repeats."""
import json
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from scripts import run_t3_joint_reranker as joint
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

rf = joint.rf
stroke = joint.stroke
OUT = stroke.RUNS / "t3_joint_ocf_gain"
CACHE = load_paths().root / ".cache_tmp" / "t3_joint_ocf_gain"
SEED = 22703
LABEL_ROWS = 256
MIX = (.15, .35, .65)
THRESHOLDS = (.15, .50)
GRID = [(mix, threshold) for mix in MIX for threshold in THRESHOLDS]
RANK_SCALE = 3.0
MAX_RESIDUAL = 8.0
LOGP, EXPECTED_GAP = 0, 9


def sample_candidates(data, rng, n_rows):
    """Sample high-evidence and randomly selected alternatives without using labels."""
    baseline = data["baseline"]
    rows = rng.choice(len(baseline), min(n_rows, len(baseline)), replace=False)
    features = data["features"][rows]
    index = data["index"][rows]
    valid = data["valid"][rows] & (index != baseline[rows, None])
    boundary = np.log1p(np.float32(joint.K))
    outside = valid & (features[:, :, 3] == boundary)
    shortlist = np.stack((
        valid, valid, outside, outside, valid, valid,
    ))
    priority = np.stack((
        -features[:, :, EXPECTED_GAP], features[:, :, LOGP], -features[:, :, 4],
        -features[:, :, 5], rng.random(valid.shape), rng.random(valid.shape),
    ))
    # For source-specific selections, require a candidate in that source's top 100.
    shortlist[2] &= features[:, :, 4] < boundary
    shortlist[3] &= features[:, :, 5] < boundary
    best = np.where(shortlist, priority, -np.inf).argmax(2)
    keep = np.zeros_like(valid)
    sample_rows = np.broadcast_to(np.arange(len(rows)), best.shape)
    chosen = shortlist[np.arange(len(best))[:, None], sample_rows, best]
    keep[sample_rows[chosen], best[chosen]] = True
    i, j = np.nonzero(keep)
    return rows[i], index[i, j], features[i, j]


def inner_targets(ctx, mouse, train, maps, design, folder, memo):
    targets = []
    for hold in range(3):
        # Reuse the identical inner candidate pools from the correctness reranker.
        input_paths = joint.inner_blocks(ctx, mouse, train, maps, design, hold, joint.CACHE / folder.name)
        parts = []
        for day, source in enumerate(input_paths):
            target = folder / f"target_r{hold}_s{day}.npz"
            if not target.exists():
                rng = np.random.default_rng(SEED + 1000 * ctx["f"] + 100 * int(mouse[-1]) + 10 * hold + day)
                with np.load(source) as z:
                    data = {k: z[k] for k in ("baseline", "index", "valid", "features")}
                rows, proposal, x = sample_candidates(data, rng, LABEL_ROWS)
                ids = ctx["ids"]
                selected_rows, inverse = np.unique(rows, return_inverse=True)
                truth = ids[rows]
                scores = eval_ocf_closed_bank(
                    np.concatenate([ids[proposal], ids[data["baseline"][selected_rows]]]),
                    np.concatenate([truth, ids[selected_rows]]), ctx["pix"], memo, n_workers=4,
                )
                gain = scores[:len(rows)] - scores[len(rows):][inverse]
                residual = gain + x[:, EXPECTED_GAP]
                joint.gate.checkpoint(target, dict(x=x, residual=residual, gain=gain))
            parts.append((source, target))
        targets.append(parts)
        print(ctx["f"], mouse, "exact training labels", hold + 1, flush=True)
    return targets


def fit(parts):
    x, y = [], []
    for _, target in parts:
        with np.load(target) as z:
            x.append(z["x"])
            y.append(z["residual"])
    clf = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=15, learning_rate=.06,
                                       min_samples_leaf=100, l2_regularization=12,
                                       early_stopping=False, random_state=SEED)
    return clf.fit(np.concatenate(x), np.concatenate(y))


def residual_scores(model, data):
    valid = data["valid"]
    features = data["features"]
    scores = np.zeros(valid.shape, dtype=np.float32)
    scores[valid] = np.clip(model.predict(features[valid]), -MAX_RESIDUAL, MAX_RESIDUAL)
    scores[data["index"] == data["baseline"][:, None]] = 0
    return scores


def decode(data, residual, mix, threshold):
    expected = -data["features"][:, :, EXPECTED_GAP]
    gain = np.where(data["valid"], expected + mix * residual, -np.inf)
    row = np.arange(len(gain))
    col = gain.argmax(1)
    return np.where(gain[row, col] >= threshold, data["index"][row, col], data["baseline"])


def recall100(ship, data, residual, mix):
    """Use the learned gain correction as a soft tilt of exp70's shortlist scores."""
    rank = np.log(np.maximum(ship, 1e-30))
    row, col = np.nonzero(data["valid"])
    rank[row, data["index"][row, col]] += (mix / RANK_SCALE) * residual[row, col]
    return stroke.hit100(rank)


def calibrate(ctx, mouse, rotations, folder, memo, fit_model=fit):
    deltas = []
    for hold, tested in enumerate(rotations):
        model = None
        daily = []
        for day, (source, _) in enumerate(tested):
            path = folder / f"delta_r{hold}_s{day}.npz"
            if path.exists():
                with np.load(path) as z:
                    daily.append(z["delta"])
                continue
            if model is None:
                model = fit_model([p for j, rotation in enumerate(rotations) if j != hold for p in rotation])
            with np.load(source) as z:
                data = {k: z[k] for k in ("baseline", "index", "valid", "features")}
            residual = residual_scores(model, data)
            pred = np.stack([decode(data, residual, *setting) for setting in GRID])
            delta = joint.rf_soft.exact_delta(data["baseline"], pred, ctx, memo)
            joint.gate.checkpoint(path, dict(delta=delta))
            daily.append(delta)
        deltas.append(np.mean(daily, axis=0))
        print(ctx["f"], mouse, "inner exact deltas", hold + 1, np.round(deltas[-1], 5), flush=True)
    scores = np.stack(deltas)
    # Always carry at least one nonzero intervention to the outer diagnostic.
    mean = scores.mean(0)
    chosen = max(range(len(GRID)), key=lambda i: (mean[i], -GRID[i][0], GRID[i][1]))
    mix, threshold = GRID[chosen]
    return dict(mix=mix, threshold=threshold, inner_abstain_preferred=bool(mean[chosen] <= 0),
                inner_exact_deltas=scores.tolist())


def outer(ctx, mouse, raw, train, maps, design, model, settings, memo):
    f, ids = ctx["f"], ctx["ids"]
    _, query = stroke.spike_inputs(train, raw)
    paint = joint.gate.prior.load_stroke(stroke.OUT / f"model_f{f}_{mouse}.pt", query[0].shape[1])
    with np.load(stroke.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        ships = z["revised"]
    with np.load(stroke.EXP70 / f"f{f}_{mouse}.npz") as z:
        truth, baseline, old_score, old_hit = (z[k] for k in ("truth", "pred", "score", "new"))
    with np.load(joint.OUT / f"f{f}_{mouse}.npz") as z:
        current_score, current_hit, current_base, current_available = (z[k] for k in ("score", "new_hit", "old_score", "available"))
    latency = joint.gate.rf_posteriors(train, [x[:, 3:4] for x in raw], design, rf.SEED + 10 * f + int(mouse[-1]))
    rows = []
    mix, threshold = settings["mix"], settings["threshold"]
    for day, (ship, rf_p, x) in enumerate(zip(ships, latency, query, strict=True)):
        contour = stroke.stroke_posterior(paint, x, day, maps)
        data = joint.candidate_union(ship, rf_p, contour, ctx["utility"])
        residual = residual_scores(model, data)
        rows.append((ids[data["baseline"]], ids[decode(data, residual, mix, threshold)],
                     recall100(ship, data, residual, mix), data["available"]))
    base, pred, hit, available = map(np.concatenate, zip(*rows))
    np.testing.assert_array_equal(truth, np.tile(ids, 3))
    np.testing.assert_array_equal(base, baseline)
    np.testing.assert_array_equal(old_hit, available[:, 0])
    np.testing.assert_array_equal(current_base, old_score)
    np.testing.assert_array_equal(current_available, available)
    changed = pred != baseline
    score = old_score.copy()
    score[changed] = eval_ocf_closed_bank(pred[changed], truth[changed], ctx["pix"], memo, n_workers=4)
    assert len(score) == 7224
    return dict(score=score, hit=hit, old_score=old_score, old_hit=old_hit, current_score=current_score,
                current_hit=current_hit, available=available, changed=changed)


def summary(cells, seed):
    def stack(key):
        return np.concatenate([c[key] for c in cells])

    old, current, new = (stack(key) for key in ("old_hit", "current_hit", "hit"))
    available = stack("available")[:, 1:].any(1)
    out = dict(rows=len(new), exp70_misses=int((~old).sum()), outside_in_union=int((~old & available).sum()),
               changed_predictions=int(stack("changed").sum()), outside_from_union=int((~old & new & available).sum()),
               outside_recovered=int((~old & new).sum()), displaced=int((old & ~new).sum()),
               current_outside_recovered=int((~old & current).sum()), current_displaced=int((old & ~current).sum()),
               new_outside_vs_current=int((~old & new & ~current).sum()),
               lost_outside_vs_current=int((~old & ~new & current).sum()))
    for arm, hit, score in (("exp70", old, "old_score"), ("current", current, "current_score")):
        out[f"vs_{arm}"] = dict(recall100=stroke.stats(100 * new, 100 * hit, rf.N, seed),
                                exact_ocf=stroke.stats(stack("score"), stack(score), rf.N, seed))
    return out


def demo():
    joint.demo()
    rng = np.random.default_rng(SEED)
    posteriors = [joint.softmax(rng.normal(size=(5, 120)), axis=1).astype(np.float32) for _ in range(3)]
    data = joint.candidate_union(*posteriors, np.eye(120, dtype=np.float32))
    rows, proposals, _ = sample_candidates(data, rng, 5)
    assert len(rows) > 0 and np.all(proposals != data["baseline"][rows])
    zero = np.zeros(data["valid"].shape, dtype=np.float32)
    np.testing.assert_array_equal(decode(data, zero, *GRID[0]), data["baseline"])
    np.testing.assert_array_equal(recall100(posteriors[0], data, zero, MIX[0]), stroke.hit100(posteriors[0]))


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    demo()
    OUT.mkdir(parents=True, exist_ok=True)
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, seed=SEED,
                  grid=GRID, label_rows_per_session=LABEL_ROWS, max_residual=MAX_RESIDUAL, rank_scale=RANK_SCALE,
                  protocol="Use the same three-retriever union and inner held-out repeats as the current joint reranker. Sample training queries uniformly and choose up to six distinct alternatives using only model features. Label by exact PNG OCF(candidate, truth) minus exact PNG OCF(exp70 pick, truth). Regress the residual over exp70's expected gain, cross-fit other repeat rotations for exact-OCF calibration, and tune mix and minimum gain on every inner row. Retain exp70 when no candidate clears the threshold. Tilt exp70 log probabilities with the same gain correction for top-100 recall. Refit on all inner rotations and compare untouched repeat four to frozen exp70 and the current joint reranker.")
    start = time.monotonic()
    path = OUT / "REPORT.json"
    for f in (0, 1):
        ctx = stroke.fold_context(f)
        pixels = ctx["pix"][ctx["ids"]]
        maps = stroke.components(pixels).astype(np.float32)
        design = rf.image_design(pixels)
        memo_path = OUT / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(memo_path if memo_path.exists() else joint.OUT / memo_path.name)
        memo.path = memo_path
        cells = []
        fold = report["folds"][str(f)] = {}
        for mouse in stroke.MICE:
            cell = OUT / f"f{f}_{mouse}.npz"
            if cell.exists():
                with np.load(cell) as z:
                    data = dict(z)
                settings = json.loads(str(data.pop("settings")))
            else:
                raw, train = stroke.mouse_raw(ctx, mouse)
                folder = CACHE / cell.stem
                folder.mkdir(parents=True, exist_ok=True)
                rotations = inner_targets(ctx, mouse, train, maps, design, folder, memo)
                settings = calibrate(ctx, mouse, rotations, folder, memo)
                model = fit([item for rotation in rotations for item in rotation])
                print(f, mouse, "frozen", settings["mix"], settings["threshold"], flush=True)
                data = outer(ctx, mouse, raw, train, maps, design, model, settings, memo)
                joint.gate.checkpoint(cell, dict(**data, settings=np.asarray(json.dumps(settings))))
            cells.append(data)
            fold[mouse] = dict(settings=settings, **summary([data], SEED + f))
            print(f, mouse, "outer", fold[mouse]["vs_exp70"]["exact_ocf"], flush=True)
            stroke.save_json(path, report)
        fold["pooled"] = summary(cells, SEED + f)
        stroke.save_json(path, report)
    report["promotion_gate_pass"] = all(
        f["pooled"]["vs_exp70"]["exact_ocf"]["delta_mean"] >= .30
        and f["pooled"]["vs_exp70"]["exact_ocf"]["z"] >= 2.5
        for f in report["folds"].values()
    )
    report["wall_s"] = time.monotonic() - start
    stroke.save_json(path, report)


if __name__ == "__main__":
    main()
