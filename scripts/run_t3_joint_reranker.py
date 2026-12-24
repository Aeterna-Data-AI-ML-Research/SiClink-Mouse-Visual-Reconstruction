"""Rerank the exp70, RF latency, and stroke-map Task 3 candidate union."""
import json
import time

import numpy as np
import torch
from scipy.special import softmax

from scripts import run_t3_rf_soft_gate as rf_soft
from scripts import run_t3_stroke_union_reranker as stroke_union
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

gate = rf_soft.gate
rf = gate.rf
stroke = stroke_union.stroke
OUT = stroke.RUNS / "t3_joint_reranker"
CACHE = load_paths().root / ".cache_tmp" / "t3_joint_reranker"
SEED = 22603
K = 100
MIX = (.02, .06, .15)


def candidate_union(ship, latency, contour, utility, *, repeat_modes=None):
    posteriors = (ship, latency, contour)
    if repeat_modes is not None:
        posteriors += (repeat_modes,)
    row = np.arange(len(ship))[:, None]
    lists = [stroke_union.sorted_top(p) for p in posteriors]
    ranks = []
    for p, top in zip(posteriors, lists):
        rank = np.full(p.shape, K, dtype=np.int16)
        rank[row, top] = np.arange(K)
        ranks.append(rank)
    index = np.concatenate(lists, axis=1)
    masks = [np.ones_like(lists[0], dtype=bool)]
    for i, top in enumerate(lists[1:], start=1):
        masks.append(np.logical_and.reduce([rank[row, top] == K for rank in ranks[:i]]))
    valid = np.concatenate(masks, axis=1)
    expected = ship @ utility.T
    baseline = expected.argmax(1)
    logp = [np.log(np.maximum(p[row, index], 1e-30)) for p in posteriors]
    ev = expected[row, index]
    features = np.stack(np.broadcast_arrays(
        *logp, *(np.log1p(rank[row, index]) for rank in ranks),
        *(value - logp[0] for value in logp[1:]), ev, expected.max(1, keepdims=True) - ev,
        utility[index, baseline[:, None]], *(p.max(1, keepdims=True) for p in posteriors),
    ), axis=-1).astype(np.float32)
    return dict(index=index.astype(np.int16), valid=valid, features=features, baseline=baseline,
                available=np.column_stack([(top == row).any(1) for top in lists]))


def update_posterior(model, ship, data):
    row, col = np.nonzero(data["valid"])
    index = data["index"][row, col]
    logits = np.full(data["valid"].shape, -np.inf, dtype=np.float32)
    logits[row, col] = model.decision_function(data["features"][row, col])
    mass = np.bincount(row, weights=ship[row, index], minlength=len(ship)).astype(ship.dtype)
    update = np.zeros_like(ship)
    update[row, index] = mass[row] * softmax(logits, axis=1)[row, col] - ship[row, index]
    return update


def train_block(data, rng):
    truth = np.arange(len(data["index"]))[:, None]
    target = data["index"] == truth
    keep = data["valid"] & (target | (rng.random(target.shape) < stroke_union.NEGATIVE_KEEP))
    return data["features"][keep], target[keep]


def demo():
    stroke.demo_smoke()
    rf.demo()
    rng = np.random.default_rng(SEED)
    posteriors = [softmax(rng.normal(size=(5, 120)), axis=1).astype(np.float32) for _ in range(3)]
    data = candidate_union(*posteriors, np.eye(120, dtype=np.float32))
    for ids, valid in zip(data["index"], data["valid"]):
        assert len(ids[valid]) == len(np.unique(ids[valid]))
    class Uniform:
        def decision_function(self, x):
            return np.zeros(len(x))
    update = update_posterior(Uniform(), posteriors[0], data)
    np.testing.assert_allclose(update.sum(1), 0, atol=1e-6)
    assert np.all(posteriors[0] + max(MIX) * update >= 0)


def inner_blocks(ctx, mouse, train, maps, design, hold, folder, *, repeat_modes=None):
    paths = [folder / f"r{hold}_s{day}.npz" for day in range(3)]
    if all(path.exists() for path in paths):
        return paths
    fold = ctx["f"]
    source = [np.delete(day, hold, axis=1) for day in train]
    query = [day[:, hold:hold + 1] for day in train]
    latency = gate.rf_posteriors(source, query, design, gate.SEED + 100 * fold + 10 * int(mouse[-1]) + hold)
    # Uses the existing uniform stroke-map checkpoints fit on the two other repeats.
    for day, (path, (ship, contour), rf_p) in enumerate(zip(
        paths, stroke_union.training_inputs(ctx, mouse, train, maps, hold), latency, strict=True
    )):
        if path.exists():
            continue
        mode_p = None if repeat_modes is None else repeat_modes[day]
        data = candidate_union(ship, rf_p, contour, ctx["utility"], repeat_modes=mode_p)
        assert ship.shape == (rf.N, rf.N)
        rng = np.random.default_rng(SEED + 1000 * fold + 100 * int(mouse[-1]) + 10 * hold + day)
        x, y = train_block(data, rng)
        temp = path.with_suffix(".partial.npz")
        np.savez(temp, ship=ship, x=x, y=y, **data)
        temp.replace(path)
    print(fold, mouse, "inner cache ready", hold + 1, flush=True)
    return paths


def fit(episodes):
    x, y = [], []
    for path in episodes:
        with np.load(path) as data:
            x.append(data["x"])
            y.append(data["y"])
    return stroke_union.fit_classifier(np.concatenate(x), np.concatenate(y))


def tune(ctx, mouse, episodes, folder, memo):
    scores = np.empty((len(episodes), len(MIX)), dtype=np.float64)
    for hold, tested in enumerate(episodes):
        delta_path = folder / f"exact_r{hold}.npz"
        if delta_path.exists():
            with np.load(delta_path) as z:
                scores[hold] = z["delta"]
            continue
        model = fit([p for j, paths in enumerate(episodes) if j != hold for p in paths])
        deltas = []
        for day, path in enumerate(tested):
            day_path = folder / f"exact_r{hold}_s{day}.npz"
            if day_path.exists():
                with np.load(day_path) as z:
                    deltas.append(z["delta"])
                continue
            with np.load(path) as z:
                ship = z["ship"]
                data = {key: z[key] for key in ("index", "valid", "features", "baseline")}
            base = ship @ ctx["utility"].T
            change = update_posterior(model, ship, data) @ ctx["utility"].T
            pred = np.stack([(base + mix * change).argmax(1) for mix in MIX])
            delta = rf_soft.exact_delta(data["baseline"], pred, ctx, memo)
            gate.checkpoint(day_path, dict(delta=delta))
            deltas.append(delta)
        scores[hold] = np.mean(deltas, axis=0)
        gate.checkpoint(delta_path, dict(delta=scores[hold]))
        print(ctx["f"], mouse, "inner exact deltas", hold + 1, scores[hold].round(5), flush=True)
    selected = int(scores.mean(0).argmax())
    return dict(mix=MIX[selected], inner_abstain_preferred=bool(scores.mean(0)[selected] <= 0),
                inner_exact_deltas=scores.tolist())


def outer(ctx, mouse, raw, train, maps, design, model, mix, memo, *, repeat_modes=None):
    f, ids = ctx["f"], ctx["ids"]
    _, query = stroke.spike_inputs(train, raw)
    paint = gate.prior.load_stroke(stroke.OUT / f"model_f{f}_{mouse}.pt", query[0].shape[1])
    with np.load(stroke.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        ship = z["revised"]
    with np.load(stroke.EXP70 / f"f{f}_{mouse}.npz") as z:
        truth, baseline, old_score, old_hit = (z[key] for key in ("truth", "pred", "score", "new"))
    with np.load(rf.OUT / f"f{f}_{mouse}.npz") as z:
        rf_hit = z["rf_latency_only_hit"]
    with np.load(stroke.OUT / f"f{f}_{mouse}.npz") as z:
        stroke_hit = z["stroke_hit"]
    latency = gate.rf_posteriors(train, [x[:, 3:4] for x in raw], design, rf.SEED + 10 * f + int(mouse[-1]))
    assert ship.shape == (3, rf.N, rf.N)
    rows = []
    for day, (p, r, x) in enumerate(zip(ship, latency, query, strict=True)):
        contour = stroke.stroke_posterior(paint, x, day, maps)
        mode_p = None if repeat_modes is None else repeat_modes[day]
        data = candidate_union(p, r, contour, ctx["utility"], repeat_modes=mode_p)
        revised = p + mix * update_posterior(model, p, data)
        np.testing.assert_allclose(revised.sum(1), p.sum(1), rtol=0, atol=1e-6)
        rows.append(dict(new_pred=ids[(revised @ ctx["utility"].T).argmax(1)],
                         new_hit=stroke.hit100(revised), base_pred=ids[data["baseline"]],
                         available=data["available"], union_size=data["valid"].sum(1)))
    out = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    np.testing.assert_array_equal(truth, np.tile(ids, 3))
    np.testing.assert_array_equal(baseline, out["base_pred"])
    np.testing.assert_array_equal(np.column_stack((old_hit, rf_hit, stroke_hit)), out["available"][:, :3])
    changed = out["new_pred"] != baseline
    score = old_score.copy()
    score[changed] = eval_ocf_closed_bank(out["new_pred"][changed], truth[changed], ctx["pix"], memo, n_workers=4)
    assert len(score) == 7224
    return dict(**out, old_score=old_score, score=score, old_hit=old_hit, changed=changed)


def summary(cells, seed):
    def stack(key):
        return np.concatenate([cell[key] for cell in cells])

    hit, new_hit = stack("old_hit"), stack("new_hit")
    _, rf_hit, stroke_hit = stack("available").T
    miss = ~hit
    offered = rf_hit | stroke_hit
    recovered = miss & new_hit
    return dict(rows=len(hit), exp70_misses=int(miss.sum()), rf_available=int((miss & rf_hit).sum()),
                stroke_available=int((miss & stroke_hit).sum()), both_available=int((miss & rf_hit & stroke_hit).sum()),
                union_available=int((miss & offered).sum()), oracle_union_recall_pct=float(100 * (hit | offered).mean()),
                recovered=int(recovered.sum()), recovered_from_union=int((recovered & offered).sum()),
                recovered_rf_only=int((recovered & rf_hit & ~stroke_hit).sum()),
                recovered_stroke_only=int((recovered & ~rf_hit & stroke_hit).sum()),
                recovered_both=int((recovered & rf_hit & stroke_hit).sum()),
                displaced=int((hit & ~new_hit).sum()), mean_union_size=float(stack("union_size").mean()),
                changed_predictions=int(stack("changed").sum()),
                recall100=stroke.stats(100 * new_hit, 100 * hit, rf.N, seed),
                exact_ocf=stroke.stats(stack("score"), stack("old_score"), rf.N, seed))


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    demo()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, seed=SEED, mix_grid=MIX,
                  protocol="Deduplicate exp70, RF and uniform stroke-map top-100 lists and retain score and rank features from all three. Learn glyph correctness with gradient boosting using all positives and 8% uniformly sampled negatives on inner repeats. Cross-fit each inner calibration rotation using the other two rotations; choose the nonzero probability redistribution fraction with highest exact inner OCF, reporting cells that favor abstention. Refit the ranker on all three inner rotations, then evaluate repeat four with frozen exp70 and unchanged expected-OCF decode. No outer tuning.")
    report_path = OUT / "REPORT.json"
    for f in (0, 1):
        ctx = stroke.fold_context(f)
        pixels = ctx["pix"][ctx["ids"]]
        maps = stroke.components(pixels).astype(np.float32)
        design = rf.image_design(pixels)
        memo_path = OUT / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(next(p for p in (memo_path, rf_soft.OUT / memo_path.name, rf.OUT / memo_path.name) if p.exists()))
        memo.path = memo_path
        fold = report["folds"][str(f)] = {}
        cells = []
        for mouse in stroke.MICE:
            path = OUT / f"f{f}_{mouse}.npz"
            if path.exists():
                with np.load(path) as z:
                    data = dict(z)
                settings = json.loads(str(data.pop("settings")))
            else:
                raw, train = stroke.mouse_raw(ctx, mouse)
                folder = CACHE / path.stem
                folder.mkdir(exist_ok=True, parents=True)
                episodes = [inner_blocks(ctx, mouse, train, maps, design, hold, folder) for hold in range(3)]
                settings = tune(ctx, mouse, episodes, folder, memo)
                model = fit([p for rotation in episodes for p in rotation])
                print(f, mouse, "frozen mix", settings["mix"], flush=True)
                data = outer(ctx, mouse, raw, train, maps, design, model, settings["mix"], memo)
                gate.checkpoint(path, dict(**data, settings=np.asarray(json.dumps(settings))))
            cells.append(data)
            fold[mouse] = dict(settings=settings, **summary([data], SEED + f))
            print(f, mouse, "outer", fold[mouse]["exact_ocf"], flush=True)
            stroke.save_json(report_path, report)
        fold["pooled"] = summary(cells, SEED + f)
        stroke.save_json(report_path, report)
    report["promotion_gate_pass"] = all(
        f["pooled"]["exact_ocf"]["delta_mean"] >= .30 and f["pooled"]["exact_ocf"]["z"] >= 2.5
        for f in report["folds"].values()
    )
    report["wall_s"] = time.monotonic() - start
    stroke.save_json(report_path, report)


if __name__ == "__main__":
    main()
