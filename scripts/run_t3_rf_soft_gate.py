"""Spread uncertainty-gated posterior mass across RF-only Task 3 candidates."""
import json
import time

import numpy as np
import torch
from scipy.special import softmax

from scripts import run_t3_rf_outside_gate as gate
from scripts import run_t3_rf_outside_reranker as reranker
from scripts.exp70_union_reranker import episodes, posterior
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

rf = gate.rf
OUT = rf.t3.RUNS / "t3_rf_soft_gate"
CACHE = load_paths().root / ".cache_tmp" / "t3_rf_soft_gate"
SEED = 22503
GRID = [(k, mass) for k in (5, 15) for mass in (.01, .03, .06)]
TEMPERATURE = 1.5


def merits(model, data):
    valid = data["valid"]
    score = np.full(valid.shape, -1000, dtype=np.float32)
    score[valid] = model.decision_function(data["features"][valid])
    return score


def confidence_bounds(records):
    confidence = np.concatenate([d["features"][:, 0, 9] for d in records])
    return tuple(float(x) for x in np.quantile(confidence, [.1, .5]))


def outside_distribution(ship, data, score, k):
    best = np.argsort(-score, axis=1, kind="stable")[:, :k]
    valid = np.take_along_axis(data["valid"], best, axis=1)
    index = np.take_along_axis(data["index"], best, axis=1)
    weights = softmax(np.take_along_axis(score, best, axis=1) / TEMPERATURE, axis=1)
    weights *= valid
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)
    out = np.zeros_like(ship)
    np.put_along_axis(out, index, weights, axis=1)
    return out


def predict(ship, data, score, utility, bounds, settings, recall=False):
    low, cap = bounds
    strength = np.clip((cap - ship.max(1)) / max(cap - low, 1e-12), 0, 1)
    strength *= data["valid"].any(1)
    base_utility = ship @ utility.T
    np.testing.assert_array_equal(base_utility.argmax(1), data["baseline"])
    for k in sorted({k for k, _ in settings}):
        outside = outside_distribution(ship, data, score, k)
        outside_utility = outside @ utility.T
        for _, mass in (s for s in settings if s[0] == k):
            alpha = (mass * strength)[:, None]
            pred = ((1 - alpha) * base_utility + alpha * outside_utility).argmax(1)
            hit = None
            if recall:
                fused = (1 - alpha) * ship + alpha * outside
                top = np.argpartition(fused, -100, axis=1)[:, -100:]
                hit = (top == np.arange(len(ship))[:, None]).any(1)
            yield (k, mass), pred, hit, alpha[:, 0]


def inner_posteriors(ctx, mouse, train, hold):
    source = [np.delete(day, hold, axis=1) for day in train]
    query = [day[:, hold:hold + 1] for day in train]
    net = gate.prior.fitted_retriever(source, ctx["ink"], ctx["f"], mouse, hold)
    with torch.no_grad():
        blocks = [(q.numpy(), g.numpy(), base, posterior(net(q, g, ctx["ink"]).numpy(), .36), None)
                  for q, g, base in episodes(source, query, ctx["kernel"])]
    return gate.prior.nested_posteriors(blocks, gate.SEED + 100 * ctx["f"] + hold)


def exact_delta(baseline, predictions, ctx, memo):
    ids = ctx["ids"]
    changed = predictions != baseline
    if not changed.any():
        return np.zeros(len(predictions))
    touched = changed.any(0)
    truth = np.broadcast_to(ids, changed.shape)
    scored = eval_ocf_closed_bank(
        np.concatenate([ids[baseline[touched]], ids[predictions[changed]]]),
        np.concatenate([ids[touched], truth[changed]]),
        ctx["pix"], memo, n_workers=4,
    )
    base = np.zeros(len(ids), dtype=np.float32)
    base[touched] = scored[:touched.sum()]
    delta = np.zeros(changed.shape, dtype=np.float32)
    delta[changed] = scored[touched.sum():] - np.broadcast_to(base, changed.shape)[changed]
    return delta.mean(1, dtype=np.float64)


def calibrate(ctx, mouse, train, records, folder, memo):
    all_delta = []
    for hold, data in enumerate(records):
        path = folder / f"inner{hold}.npz"
        if path.exists():
            with np.load(path) as checkpoint:
                all_delta.append(checkpoint["delta"])
            continue
        others = [record for j, record in enumerate(records) if j != hold]
        model = reranker.fit_ranker(others, SEED + hold)
        bounds = confidence_bounds(others)
        deltas = []
        for day, (ship, _) in enumerate(inner_posteriors(ctx, mouse, train, hold)):
            region = slice(day * rf.N, (day + 1) * rf.N)
            current = {key: value[region] for key, value in data.items()}
            np.testing.assert_array_equal(ship.max(1), current["features"][:, 0, 9])
            predictions = {setting: pred for setting, pred, _, _ in
                           predict(ship, current, merits(model, current), ctx["utility"], bounds, GRID)}
            deltas.append(exact_delta(current["baseline"], np.stack([predictions[s] for s in GRID]), ctx, memo))
        assert len(deltas) == 3
        values = np.mean(deltas, axis=0)
        gate.checkpoint(path, dict(delta=values))
        all_delta.append(values)
        print(ctx["f"], mouse, "inner repeat", hold + 1, "exact deltas", np.round(values, 5), flush=True)
    values = np.stack(all_delta)
    choice = int(values.mean(0).argmax())
    return GRID[choice], dict(inner_delta_by_repeat=values.tolist(), inner_abstain_preferred=bool(values.mean(0)[choice] <= 0))


def evaluate(ctx, mouse, raw, train, design, model, bounds, setting, memo):
    f, ids = ctx["f"], ctx["ids"]
    with np.load(rf.t3.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        ship = z["revised"]
    with np.load(rf.t3.EXP70 / f"f{f}_{mouse}.npz") as z:
        base_pred, old, hits, truth = (z[k] for k in ("pred", "score", "new", "truth"))
    with np.load(rf.OUT / f"f{f}_{mouse}.npz") as z:
        rf_hits = z["rf_latency_only_hit"]
    shape = gate.rf_posteriors(train, [a[:, 3:4] for a in raw], design, rf.SEED + 10 * f + int(mouse[-1]))
    blocks = []
    for p, q in zip(ship, shape):
        data = reranker.candidates(p, q, ctx["utility"])
        _, pred, hit, alpha = next(predict(p, data, merits(model, data), ctx["utility"], bounds, [setting], recall=True))
        blocks.append((ids[pred], hit, alpha, ids[data["baseline"]], data["old_hit"], data["rf_hit"]))
    pred, hit, alpha, baseline, baseline_hit, rf_hit = map(np.concatenate, zip(*blocks))
    np.testing.assert_array_equal(truth, np.tile(ids, 3))
    np.testing.assert_array_equal(baseline, base_pred)
    np.testing.assert_array_equal(baseline_hit, hits)
    np.testing.assert_array_equal(rf_hit, rf_hits)
    assert len(pred) == 7224
    changed = pred != baseline
    score = old.copy()
    score[changed] = eval_ocf_closed_bank(pred[changed], truth[changed], ctx["pix"], memo, n_workers=4)
    return dict(old=old, score=score, hits=hits, hit=hit, alpha=alpha, changed=changed, rf_hits=rf_hits)


def summary(cells, seed):
    def stack(key):
        return np.concatenate([cell[key] for cell in cells])

    hit, hits, alpha = stack("hit"), stack("hits"), stack("alpha")
    miss = ~hits
    return dict(rows=len(hit), exp70_misses=int(miss.sum()), recovered=int((miss & hit).sum()),
                displaced=int((hits & ~hit).sum()), rf_available=int((miss & stack("rf_hits")).sum()),
                gated_rows=int((alpha > 0).sum()), mean_mass=float(alpha.mean()),
                changed_predictions=int(stack("changed").sum()),
                recall100=rf.t3.stats(100 * hit, 100 * hits, rf.N, seed),
                exact_ocf=rf.t3.stats(stack("score"), stack("old"), rf.N, seed))


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    rf.demo()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={}, grid=GRID,
                  softmax_temperature=TEMPERATURE, seed=SEED,
                  protocol="Three inner held-out repeat rotations. Fit the outside ranker and confidence bounds on the other two rotations. Select candidate count and maximum mass by mean exact inner PNG OCF. Always evaluate the best nonzero setting as a diagnostic, including cells where zero mass wins inner validation. Mix the tempered outside distribution into exp70 with a continuous confidence ramp between the 10th percentile and median. Decode the mixed posterior via the existing expected-OCF utility.")
    dest = OUT / "REPORT.json"
    for f in (0, 1):
        ctx = rf.fold_context(f)
        design = rf.image_design(ctx["pix"][ctx["ids"]])
        memo_path = OUT / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(next(p for p in (memo_path, gate.OUT / memo_path.name, rf.OUT / memo_path.name) if p.exists()))
        memo.path = memo_path
        report["folds"][str(f)] = fold = {}
        cells = []
        for mouse in rf.t3.MICE:
            checkpoint = OUT / f"f{f}_{mouse}.npz"
            if not checkpoint.exists():
                folder = CACHE / checkpoint.stem
                folder.mkdir(parents=True, exist_ok=True)
                raw, train = rf.mouse_raw(ctx, mouse)
                records = []
                for hold in range(3):
                    with np.load(reranker.CACHE / checkpoint.stem / f"inner{hold}.npz") as z:
                        records.append(dict(z))
                    assert records[-1]["index"].shape == (7224, 100)
                choice, settings = calibrate(ctx, mouse, train, records, folder, memo)
                bounds = confidence_bounds(records)
                model = reranker.fit_ranker(records, SEED)
                del records
                settings.update(k=choice[0], max_mass=choice[1], exp70_confidence_bounds=bounds)
                print(f, mouse, "locked", settings, flush=True)
                data = evaluate(ctx, mouse, raw, train, design, model, bounds, choice, memo)
                gate.checkpoint(checkpoint, dict(**data, settings=np.asarray(json.dumps(settings))))
            else:
                with np.load(checkpoint) as z:
                    data = dict(z)
                settings = json.loads(str(data.pop("settings")))
            cells.append(data)
            fold[mouse] = dict(settings=settings, **summary([data], SEED + f))
            print(f, mouse, fold[mouse]["exact_ocf"], flush=True)
            rf.t3.save_json(dest, report)
        fold["pooled"] = summary(cells, SEED + f)
        rf.t3.save_json(dest, report)
    report["promotion_gate_pass"] = all(
        f["pooled"]["exact_ocf"]["delta_mean"] >= .30 and f["pooled"]["exact_ocf"]["z"] >= 2.5
        for f in report["folds"].values()
    )
    report["wall_s"] = time.monotonic() - start
    rf.t3.save_json(dest, report)


if __name__ == "__main__":
    main()
