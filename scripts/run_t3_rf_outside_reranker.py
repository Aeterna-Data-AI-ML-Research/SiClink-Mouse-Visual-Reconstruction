"""Rerank every RF-only candidate before the Task 3 confidence gate."""
import json
import time

import numpy as np
import torch

from scripts import run_t3_rf_outside_gate as gate
from scripts import run_t3_stroke_union_reranker as union
from scripts.exp70_union_reranker import episodes, posterior
from scripts.run_exp166_t3_hungarian import eval_ocf_closed_bank
from siclink.ocf_bank import ExactPairOCFMemo
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths


rf = gate.rf
OUT = rf.t3.RUNS / "t3_rf_outside_reranker"
CACHE = load_paths().root / ".cache_tmp" / "t3_rf_outside_reranker"
SEED = 22403


def candidates(ship, shape, utility):
    index, valid, feat, incumbent = union.candidates(ship, shape, utility)
    k = union.SIZE
    assert k == 100
    rows = np.arange(len(ship))
    truth = rows[:, None]
    return dict(index=index[:, k:].copy(), valid=valid[:, k:].copy(), features=feat[:, k:].copy(),
                baseline=incumbent, dropped=index[rows, k - 1], old_hit=(index[:, :k] == truth).any(1),
                rf_hit=(index[:, k:] == truth).any(1))


def join(blocks):
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def prepare_inner(ctx, mouse, train, design, hold, folder):
    path = folder / f"inner{hold}.npz"
    if path.exists():
        with np.load(path) as z:
            return dict(z)
    f = ctx["f"]
    source = [np.delete(x, hold, axis=1) for x in train]
    query = [x[:, hold:hold + 1] for x in train]
    shape = gate.rf_posteriors(source, query, design, gate.SEED + 100 * f + 10 * int(mouse[-1]) + hold)
    net = gate.prior.fitted_retriever(source, ctx["ink"], f, mouse, hold)
    blocks = []
    with torch.no_grad():
        for day, (q, g, base) in enumerate(episodes(source, query, ctx["kernel"])):
            blocks.append((q.numpy(), g.numpy(), base, posterior(net(q, g, ctx["ink"]).numpy(), .36), shape[day]))
    data = join([candidates(p, s, ctx["utility"]) for p, s in gate.prior.nested_posteriors(blocks, gate.SEED + 100 * f + hold)])
    assert data["index"].shape == (7224, 100)
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    print(f, mouse, "inner candidates", hold + 1, flush=True)
    return data


def fit_ranker(records, seed):
    rng = np.random.default_rng(seed)
    x, y = [], []
    for d in records:
        target = d["index"] == (np.arange(len(d["index"])) % rf.N)[:, None]
        keep = d["valid"] & (target | (rng.random(target.shape) < union.NEGATIVE_KEEP))
        x.append(d["features"][keep])
        y.append(target[keep])
    return union.fit_classifier(np.concatenate(x), np.concatenate(y))


def propose(model, data, utility):
    """Score all outside candidates, preserving the original top-100 boundary."""
    valid, features = data["valid"], data["features"]
    n = len(valid)
    rows = np.arange(n)
    merit = np.full(valid.shape, -1000., dtype=np.float32)
    merit[valid] = model.decision_function(features[valid])
    picked = merit.argmax(1)
    proposal = data["index"][rows, picked]
    baseline = data["baseline"]
    best, second = np.sort(np.partition(merit, -2, axis=1)[:, -2:], axis=1).T[::-1]
    winner = features[rows, picked]
    # Feature 9 of the union design is exp70's maximum posterior, used for the
    # same lower-half uncertainty filter as the earlier single-proposal gate.
    assert np.all(valid[rows, picked] == valid.any(1))
    x = np.column_stack((winner[:, 9], winner[:, [0, 1, 4, 6, 10, 11, 12]], best, best - second))
    truth = rows % len(utility)
    return dict(features=x.astype(np.float32), proposal=proposal, baseline=baseline,
                eligible=valid.any(1), target=utility[proposal, truth] - utility[baseline, truth],
                **{k: data[k] for k in ("dropped", "old_hit", "rf_hit")})


def outer(ctx, mouse, raw, train, design, ranker, gate_model, cap, threshold, memo):
    f, ids = ctx["f"], ctx["ids"]
    with np.load(rf.t3.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        frozen = z["revised"]
    with np.load(rf.t3.EXP70 / f"f{f}_{mouse}.npz") as z:
        base_pred, old, hits, truth = (z[k] for k in ("pred", "score", "new", "truth"))
    with np.load(rf.OUT / f"f{f}_{mouse}.npz") as z:
        rf_hits = z["rf_latency_only_hit"]
    shape = gate.rf_posteriors(train, [a[:, 3:4] for a in raw], design, rf.SEED + 10 * f + int(mouse[-1]))
    row = join([propose(ranker, candidates(p, q, ctx["utility"]), ctx["utility"]) for p, q in zip(frozen, shape)])
    np.testing.assert_array_equal(truth, np.tile(ids, 3))
    np.testing.assert_array_equal(ids[row["baseline"]], base_pred)
    np.testing.assert_array_equal(row["old_hit"], hits)
    np.testing.assert_array_equal(row["rf_hit"], rf_hits)
    use = np.zeros(len(old), dtype=bool) if threshold is None else (gate.eligible(row, cap) & (gate_model.predict(row["features"]) >= threshold))
    score, hit = old.copy(), hits.copy()
    proposed = (ids[row["proposal"]] == truth) & row["eligible"]
    if use.any():
        score[use] = eval_ocf_closed_bank(ids[row["proposal"][use]], truth[use], ctx["pix"], memo, n_workers=4)
        hit[use] = proposed[use] | (hits[use] & (ids[row["dropped"][use]] != truth[use]))
    assert len(score) == 7224
    return dict(old=old, score=score, hits=hits, hit=hit, used=use, rf_hits=rf_hits, proposed=proposed)


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    rf.demo()
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={},
                  protocol="Rerank all candidates in RF top 100 outside exp70 top 100. Fit gradient boosting on candidate correctness, retaining all inner positives and sampled negatives. Use other repeat rotations to produce reranker predictions for the inner gate. Use the same ridge gate, lower-half exp70 confidence restriction, exact OCF threshold grid and abstention as the single-proposal experiment. If promoted, swap one shortlist slot and output the proposed glyph.")
    dest = OUT / "REPORT.json"
    for f in (0, 1):
        ctx = rf.fold_context(f)
        design = rf.image_design(ctx["pix"][ctx["ids"]])
        path = OUT / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(next(p for p in (path, gate.OUT / path.name, rf.OUT / path.name) if p.exists()))
        memo.path = path
        report["folds"][str(f)] = fold = {}
        cells = []
        for mouse in rf.t3.MICE:
            folder = CACHE / f"f{f}_{mouse}"
            folder.mkdir(parents=True, exist_ok=True)
            checkpoint = OUT / f"f{f}_{mouse}.npz"
            if not checkpoint.exists():
                raw, train = rf.mouse_raw(ctx, mouse)
                records = [prepare_inner(ctx, mouse, train, design, i, folder) for i in range(3)]
                oof = [propose(fit_ranker([a for j, a in enumerate(records) if j != i], SEED + i), r, ctx["utility"])
                       for i, r in enumerate(records)]
                model, cap, threshold, table = gate.calibrate(oof, ctx["ids"], ctx["pix"], memo)
                settings = dict(threshold=threshold, exp70_max_p_cap=cap, inner=table,
                                inner_correct_outside_proposals=[int(np.sum(r["eligible"] & (r["proposal"] == np.arange(7224) % rf.N))) for r in oof])
                print(f, mouse, "locked threshold", threshold, flush=True)
                ranker = fit_ranker(records, SEED)
                del records, oof
                data = outer(ctx, mouse, raw, train, design, ranker, model, cap, threshold, memo)
                gate.checkpoint(checkpoint, dict(**data, settings=np.asarray(json.dumps(settings))))
            else:
                with np.load(checkpoint) as z:
                    data = dict(z)
                settings = json.loads(str(data.pop("settings")))
            cells.append(data)
            fold[mouse] = dict(settings=settings, **gate.summary([data], SEED + f))
            print(f, mouse, "outer", fold[mouse]["promoted"], fold[mouse]["exact_ocf"]["delta_mean"], flush=True)
            rf.t3.save_json(dest, report)
        fold["pooled"] = gate.summary(cells, SEED + f)
        rf.t3.save_json(dest, report)
    report["promotion_gate_pass"] = all(f["pooled"]["exact_ocf"]["delta_mean"] >= .30 and f["pooled"]["exact_ocf"]["z"] >= 2.5 for f in report["folds"].values())
    report["wall_s"] = time.monotonic() - start
    rf.t3.save_json(dest, report)


if __name__ == "__main__":
    main()
