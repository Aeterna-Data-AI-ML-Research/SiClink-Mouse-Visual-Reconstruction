"""EXP199 stage RANK: T3 top-K reranker, leave-one-session-out training, fold 0 select / fold 1 read."""
import json
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts.run_exp199_t3_reranker_v2 import FEATS, MICE, OUT_NAME, log
from scripts.run_exp166_t3_hungarian import EXP70, decode_mbr, fold_context, open_memo, stats
from scripts.exp70_union_reranker import RUNS, eval_ocf_closed_bank

KS = (20, 50)
ALPHAS = (0.25, 0.5, 1.0, 2.0)
ARMS = (["rr_K50_argmax"] + [f"rr_K{k}_mbr" for k in KS] + [f"rr_K{k}_a{a:g}" for k in KS for a in ALPHAS])
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
           early_stopping=False, random_state=199)
N_WORKERS = int(os.environ.get("N_WORKERS", "4"))


def load(f, mouse, j):
    with np.load(RUNS / OUT_NAME / "cells" / f"f{f}" / f"{mouse}_b{j}.npz") as z:
        assert list(z["feats"]) == FEATS
        return dict(cand=z["cand"].astype(np.int64), X=z["X"].astype(np.float32), pred=z["pred"].astype(np.int64),
                    R=z["R"].astype(np.float32))


def fit(cells, n):
    X = np.concatenate([c["X"].reshape(-1, len(FEATS)) for c in cells])
    y = np.concatenate([(c["cand"] == np.arange(n)[:, None]).ravel() for c in cells]).astype(np.int8)
    return HistGradientBoostingClassifier(**HGB).fit(X, y)


def softmax(s):
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def decode_arms(model, cell, U, n):
    cand, R = cell["cand"], cell["R"]
    s = model.decision_function(cell["X"].reshape(-1, len(FEATS))).reshape(n, -1)
    out = {"ctrl": cell["pred"], "rr_K50_argmax": cand[np.arange(n), s.argmax(1)]}
    L = np.log(np.maximum(R.astype(np.float64), 1e-30))
    scale = float(np.median(L.std(1)))
    rows = np.arange(n)[:, None]
    for k in KS:
        Q = np.zeros((n, n), np.float32)
        Q[rows, cand[:, :k]] = softmax(s[:, :k])
        out[f"rr_K{k}_mbr"] = decode_mbr(Q, U)
        zk = s[:, :k]
        zk = (zk - zk.mean(1, keepdims=True)) / np.maximum(zk.std(1, keepdims=True), 1e-6)
        bonus = np.repeat(zk.min(1, keepdims=True), n, 1)
        bonus[rows, cand[:, :k]] = zk
        for a in ALPHAS:
            out[f"rr_K{k}_a{a:g}"] = decode_mbr(softmax(L + a * scale * bonus).astype(np.float32), U)
    return out


def run_fold(f):
    ctx = fold_context(f)
    n, ids, U = ctx["n"], ctx["ids"], ctx["utility"]
    memo = open_memo(f)
    cells = {(m, j): load(f, m, j) for m in MICE for j in range(3)}
    truth = np.arange(n)
    res = dict(hit={}, truth_rank={}, scores={})
    sc = {}
    for j in range(3):
        model = fit([cells[(m, i)] for m in MICE for i in range(3) if i != j], n)
        for m in MICE:
            preds = decode_arms(model, cells[(m, j)], U, n)
            for a, p in preds.items():
                sc[(m, j, a)] = np.asarray(eval_ocf_closed_bank(ids[p], ids[truth], ctx["pix"], memo, n_workers=N_WORKERS),
                                           np.float32)
                res["hit"][f"{m}|b{j}|{a}"] = float((p == truth).mean())
            pos = (cells[(m, j)]["cand"] == truth[:, None])
            r = np.where(pos.any(1), pos.argmax(1), 99)
            res["truth_rank"][f"{m}|b{j}"] = {"1": float((r == 0).mean()), "2-5": float(((r >= 1) & (r < 5)).mean()),
                                               "6-20": float(((r >= 5) & (r < 20)).mean()),
                                               "21-50": float(((r >= 20) & (r < 50)).mean()), ">50": float((r == 99).mean())}
            log(f"f{f} {m} b{j}: ctrl {sc[(m, j, 'ctrl')].mean():.3f}/hit {100 * res['hit'][f'{m}|b{j}|ctrl']:.2f}% | " +
                " ".join(f"{a} {sc[(m, j, a)].mean() - sc[(m, j, 'ctrl')].mean():+.3f}" for a in ARMS)
                + f" | truth rank {res['truth_rank'][f'{m}|b{j}']}")
    for m in MICE:
        with np.load(EXP70 / f"f{f}_{m}.npz") as z:
            ctrl = np.concatenate([sc[(m, j, "ctrl")] for j in range(3)])
            np.testing.assert_allclose(ctrl, z["score"], atol=1e-3)
    vs = {}
    for a in ARMS:
        e = {m: stats(np.concatenate([sc[(m, j, a)] for j in range(3)]),
                      np.concatenate([sc[(m, j, "ctrl")] for j in range(3)]), n, seed=199 + f) for m in MICE}
        both = lambda arm: np.concatenate([sc[(m, j, arm)] for m in MICE for j in range(3)])
        e["both"] = stats(both(a), both("ctrl"), n, seed=199 + f)
        vs[a] = {k: dict(delta=v["candidate"] - v["control"], z=v.get("z")) for k, v in e.items()}
    hit_arm = {a: {m: float(np.mean([res["hit"][f"{m}|b{j}|{a}"] for j in range(3)])) for m in MICE} for a in ["ctrl", *ARMS]}
    res.update(vs_ctrl=vs, hit_by_arm=hit_arm)
    return res, sc


def rank_main():
    t0 = time.time()
    out = RUNS / OUT_NAME
    rep = dict(experiment="EXP199_T3_RERANKER_V2", arms=ARMS, hgb=HGB, feats=FEATS, ALLOW_KAGGLE_SUBMIT=False)
    r0, s0 = run_fold(0)
    key = lambda a: (min(r0["vs_ctrl"][a]["mice1"]["delta"], r0["vs_ctrl"][a]["mice2"]["delta"]), r0["vs_ctrl"][a]["both"]["delta"])
    sel = max(ARMS, key=key)
    advance = r0["vs_ctrl"][sel]["both"]["delta"] > 0 and key(sel)[0] >= 0
    for a in ARMS:
        v = r0["vs_ctrl"][a]
        log(f"f0 {a}: m1 {v['mice1']['delta']:+.3f} m2 {v['mice2']['delta']:+.3f} both {v['both']['delta']:+.3f} z {v['both']['z']:.2f}"
            f" | hit {r0['hit_by_arm'][a]}")
    log(f"f0 selected {sel} advance={advance} (ctrl hit {r0['hit_by_arm']['ctrl']})")
    rep.update(fold0=r0, selected=sel, advance=advance)
    r1, s1 = run_fold(1)
    rep["fold1"] = r1
    v = r1["vs_ctrl"][sel]
    worst = min(v["mice1"]["delta"], v["mice2"]["delta"])
    rep["pooled"] = {a: (r0["vs_ctrl"][a]["both"]["delta"] + r1["vs_ctrl"][a]["both"]["delta"]) / 2 for a in ARMS}
    rep["verdict"] = ("KILL_F0" if not advance else
                      "PASS" if v["both"]["delta"] > 0 and (v["both"]["z"] or 0) >= 1.5 and worst >= -0.5 else
                      "WEAK_POSITIVE" if v["both"]["delta"] > 0 else "KILL_F1")
    for a in ARMS:
        log(f"f1 {a}: both {r1['vs_ctrl'][a]['both']['delta']:+.3f} z {r1['vs_ctrl'][a]['both']['z']:.2f} | hit {r1['hit_by_arm'][a]}")
    rep["wall_min"] = round((time.time() - t0) / 60, 1)
    (out / "REPORT_rank.json").write_text(json.dumps(rep, indent=1, default=float))
    log(f"selected {sel} advance={advance} f1 {v['both']['delta']:+.3f} z {v['both']['z']:.2f} worst {worst:+.3f} "
        f"-> {rep['verdict']} ({rep['wall_min']} min)")
