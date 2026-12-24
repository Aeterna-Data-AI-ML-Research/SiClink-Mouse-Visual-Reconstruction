"""Learn when to replace an uncertain exp70 pick with an outside-top-100 RF glyph."""
import json
import time

import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import run_t3_rf_latency_decoder as rf
from scripts import run_t3_stroke_promotion_gate as prior
from scripts.exp70_union_reranker import episodes, posterior
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

OUT = rf.t3.RUNS / "t3_rf_outside_gate"
THRESHOLDS = (None, 3., 2., 1., .5)
SEED = 22303


def checkpoint(path, values):
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **values)
    tmp.replace(path)


def rf_posteriors(source, queries, design, seed):
    rng = np.random.default_rng(seed)
    _, latency, _ = rf.select_latency(source, design, rng)
    raw = [np.concatenate([a, b], axis=1) for a, b in zip(source, queries)]
    scores, _ = rf.decode_evidence(raw, design, rf.STARTS[latency], fit_repeats=source[0].shape[1])
    return softmax(scores / rf.STANDALONE_TAU, axis=-1)


def inner(ctx, mouse, train, design, hold, folder):
    path = folder / f"inner{hold}.npz"
    if path.exists():
        with np.load(path) as z:
            return dict(z)
    f = ctx["f"]
    source = [np.delete(x, hold, axis=1) for x in train]
    query = [x[:, hold:hold + 1] for x in train]
    shape = rf_posteriors(source, query, design, SEED + 100 * f + 10 * int(mouse[-1]) + hold)
    net = prior.fitted_retriever(source, ctx["ink"], f, mouse, hold)
    blocks = []
    with torch.no_grad():
        for day, (q, g, base) in enumerate(episodes(source, query, ctx["kernel"])):
            blocks.append((q.numpy(), g.numpy(), base, posterior(net(q, g, ctx["ink"]).numpy(), .36), shape[day]))
    rows = [prior.offer(ship, p, ctx["utility"]) for ship, p in prior.nested_posteriors(blocks, SEED + 100 * f + hold)]
    result = {k: np.concatenate([d[k] for d in rows]) for k in rows[0]}
    assert len(result["eligible"]) == 7224
    checkpoint(path, result)
    print(f, mouse, "inner repeat", hold + 1, flush=True)
    return result


def fit_gate(records):
    x = np.concatenate([d["features"] for d in records])
    cap = float(np.median(x[:, 0]))
    fit = (x[:, 0] <= cap) & np.concatenate([d["eligible"] & (d["proposal"] != d["baseline"]) for d in records])
    y = np.concatenate([d["target"] for d in records])
    assert fit.sum() > 32
    return make_pipeline(StandardScaler(), Ridge(alpha=150)).fit(x[fit], y[fit]), cap


def eligible(row, cap):
    return (row["features"][:, 0] <= cap) & row["eligible"] & (row["proposal"] != row["baseline"])


def calibrate(records, ids, pix, memo):
    table = {t: [] for t in THRESHOLDS}
    truth = np.tile(ids, 3)
    for i, row in enumerate(records):
        gate, cap = fit_gate([a for j, a in enumerate(records) if i != j])
        pred = gate.predict(row["features"])
        use = eligible(row, cap)
        possible = use & (pred >= min(t for t in THRESHOLDS if t is not None))
        delta = np.zeros(len(truth), dtype=np.float32)
        if possible.any():
            a, b = (ids[row[k][possible]] for k in ("baseline", "proposal"))
            old, new = np.split(eval_ocf_closed_bank(np.r_[a, b], np.tile(truth[possible], 2), pix, memo, n_workers=4), 2)
            delta[possible] = new - old
        for t in THRESHOLDS:
            take = np.zeros_like(use) if t is None else use & (pred >= t)
            table[t].append((int(take.sum()), float(np.where(take, delta, 0).mean())))
    chosen = max(THRESHOLDS, key=lambda t: np.mean([r[1] for r in table[t]]))
    model, cap = fit_gate(records)
    return model, cap, chosen, [{"threshold": t, "by_repeat": table[t]} for t in THRESHOLDS]


def outer(ctx, mouse, raw, train, design, gate, cap, threshold, memo):
    f, ids = ctx["f"], ctx["ids"]
    with np.load(rf.t3.BASE_CACHE / f"revised_f{f}_{mouse}.npz") as z:
        frozen = z["revised"]
    with np.load(rf.t3.EXP70 / f"f{f}_{mouse}.npz") as z:
        base_pred, old, hits, truth = (z[k] for k in ("pred", "score", "new", "truth"))
    with np.load(rf.OUT / f"f{f}_{mouse}.npz") as z:
        rf_hits = z["rf_latency_only_hit"]
    np.testing.assert_array_equal(truth, np.tile(ids, 3))
    shape = rf_posteriors(train, [a[:, 3:4] for a in raw], design, rf.SEED + 10 * f + int(mouse[-1]))
    records = [prior.offer(p, q, ctx["utility"]) for p, q in zip(frozen, shape)]
    row = {k: np.concatenate([a[k] for a in records]) for k in records[0]}
    np.testing.assert_array_equal(ids[row["baseline"]], base_pred)
    np.testing.assert_array_equal(row["old_hit"], hits)
    np.testing.assert_array_equal(row["stroke_hit"], rf_hits)
    use = np.zeros(len(old), dtype=bool) if threshold is None else (eligible(row, cap) & (gate.predict(row["features"]) >= threshold))
    pred = base_pred.copy()
    score, hit = old.copy(), hits.copy()
    pred[use] = ids[row["proposal"][use]]
    if use.any():
        score[use] = eval_ocf_closed_bank(pred[use], truth[use], ctx["pix"], memo, n_workers=4)
        hit[use] = ((pred[use] == truth[use]) | (hits[use] & (ids[row["dropped"][use]] != truth[use])))
    assert len(old) == 7224
    return dict(old=old, score=score, hits=hits, hit=hit, used=use, rf_hits=rf_hits, proposed=ids[row["proposal"]] == truth)


def summary(cells, seed):
    def v(key):
        return np.concatenate([r[key] for r in cells])

    old, hits, hit = v("old"), v("hits"), v("hit")
    miss = ~hits
    return dict(rows=len(old), promoted=int(v("used").sum()), exp70_misses=int(miss.sum()),
                available_in_rf_top100=int((miss & v("rf_hits")).sum()), correct_outside_proposals=int((miss & v("proposed")).sum()),
                recovered=int((miss & hit).sum()), displaced=int((hits & ~hit).sum()),
                recall100=rf.t3.stats(100 * hit, 100 * hits, rf.N, seed),
                exact_ocf=rf.t3.stats(v("score"), old, rf.N, seed))


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    rf.demo()
    start = time.monotonic()
    OUT.mkdir(exist_ok=True, parents=True)
    report = dict(ALLOW_KAGGLE_SUBMIT=False, exp192_locked=True, folds={},
                  protocol="On inner repeats, reconstruct exp70 with two-repeat models and glyph-cross-fitted reranking, fit RF weights and latency only on the other two repeats. Propose one RF top-100 glyph outside exp70's top 100, scored by log RF posterior plus 0.25 log exp70 posterior. Ridge predicts utility improvement among uncertain queries; rotate held-out inner repeats to select an exact PNG OCF threshold or abstain. Outer uses frozen exp70 and the three-repeat RF fit. A gated promotion replaces the weakest top-100 slot and uses the proposed glyph as the final image.")
    dest = OUT / "REPORT.json"
    for f in (0, 1):
        ctx = rf.fold_context(f)
        ids, pix = ctx["ids"], ctx["pix"]
        design = rf.image_design(pix[ids])
        local = OUT / f"pairs_f{f}.npz"
        memo = ExactPairOCFMemo(local if local.exists() else rf.OUT / f"pairs_f{f}.npz")
        memo.path = local
        cells = []
        report["folds"][str(f)] = fold = {}
        for mouse in rf.t3.MICE:
            folder = OUT / f"f{f}_{mouse}"
            folder.mkdir(exist_ok=True)
            path = folder / "outer.npz"
            settings = folder / "settings.json"
            if not (path.exists() and settings.exists()):
                raw, train = rf.mouse_raw(ctx, mouse)
                records = [inner(ctx, mouse, train, design, i, folder) for i in range(3)]
                gate, cap, setting, table = calibrate(records, ids, pix, memo)
                rf.t3.save_json(settings, dict(threshold=setting, exp70_max_p_cap=cap, inner=table))
                print(f, mouse, "locked threshold", setting, flush=True)
                checkpoint(path, outer(ctx, mouse, raw, train, design, gate, cap, setting, memo))
            with np.load(path) as z:
                data = dict(z)
            cells.append(data)
            fold[mouse] = dict(settings=json.loads(settings.read_text()), **summary([data], SEED + f))
            print(f, mouse, "outer", fold[mouse]["promoted"], fold[mouse]["exact_ocf"]["delta_mean"], flush=True)
            rf.t3.save_json(dest, report)
        fold["pooled"] = summary(cells, SEED + f)
        rf.t3.save_json(dest, report)
    report["promotion_gate_pass"] = all(f["pooled"]["exact_ocf"]["delta_mean"] >= .30 and f["pooled"]["exact_ocf"]["z"] >= 2.5 for f in report["folds"].values())
    report["wall_s"] = time.monotonic() - start
    rf.t3.save_json(dest, report)


if __name__ == "__main__":
    main()
