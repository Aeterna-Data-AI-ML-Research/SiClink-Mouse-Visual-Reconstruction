"""EXP200 — T3 learned gate that promotes stroke-retriever glyphs from outside exp70's top 100.

Spec (M, 2026-12-11): "try a learned gate to promote glyphs the stroke-map retriever finds outside exp70's top 100.
train on inner held-out repeats, compare recall and exact OCF on both full folds".

Stroke-map retriever = the EXP188 oriented-stroke component likelihood (scripts/run_exp188_t3_stroke_ll.py:
stroke-energy + ink-density maps -> ridge-predicted per-session templates -> Gaussian LL of the query).
Candidates (written by scripts/run_exp199_t3_reranker_v2.py extract, files *_g200.npz): per row the stroke top-20
glyphs that are NOT in exp70's top 100 (by the shipped `revised` posterior), with gate features (stroke z, rank and
gap; exp70 top-1 probability and entropy; the glyph's revised z / rank, exp69 base and Retriever z / rank, EXP186 /
EXP187 z; OCF utility to exp70's top 5 (mean, max); ink; hub-ness).

Gate: HistGradientBoostingClassifier, target = candidate is the true glyph.
Arms (decode = shipped per-row MBR argmax(R @ U.T) on the modified posterior R):
  gate_alone   replace the shipped pick by the row's best promoted glyph when its gate probability > thr
  gate_insert  R[c] <- max(R[c], w * p_gate(c) * max_row R) for every promoted glyph, renormalise, MBR
Nested, inner-only selection, so BOTH folds are clean reads: for each fold and each held-out session j, the gate
and its thr / w are chosen by leave-one-session-out on the other two sessions (train on one, score the other,
maxmin over mice of the summed OCF gain), then the gate is refit on both and applied once to session j.
Per fold vs shipped exp70: top-100 recall, top-1 recall (= exact-hit rate), exact OCF, paired glyph bootstrap z.
Rule 1 must hold on both folds; EXP192 stays the live stack otherwise. ALLOW_KAGGLE_SUBMIT = False.

Usage: python scripts/run_exp200_t3_stroke_gate.py (after FOLD=0,1 STAGE=extract of run_exp199)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_exp199_t3_reranker_v2 import FEATS200, G_SRC, G_SUF, MICE, OUT_NAME, M200  # noqa: E402
from scripts.run_exp166_t3_hungarian import EXP70, decode_mbr, fold_context, open_memo, stats  # noqa: E402
from scripts.exp70_union_reranker import RUNS, eval_ocf_closed_bank  # noqa: E402

THRS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
WS = (0.25, 0.5, 1.0, 2.0, 4.0)
HGB = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
           early_stopping=False, random_state=200)
OUT = RUNS / "exp200_t3_stroke_gate" / G_SUF.lstrip("_")
N_WORKERS = int(os.environ.get("N_WORKERS", "4"))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e200] {msg}", flush=True)


def load(f, m, j):
    d = RUNS / OUT_NAME / "cells" / f"f{f}"
    with np.load(d / f"{m}_b{j}{G_SUF}.npz") as z:
        assert list(z["feats"]) == FEATS200
        cand, X = z["cand"].astype(np.int64), z["X"].astype(np.float32)
    with np.load(d / f"{m}_b{j}.npz") as z:
        R, pred = z["R"].astype(np.float32), z["pred"].astype(np.int64)
    R /= R.sum(1, keepdims=True)
    return dict(cand=cand, X=X, R=R, pred=pred)


def fit(cells, n):
    X = np.concatenate([c["X"].reshape(-1, len(FEATS200)) for c in cells])
    y = np.concatenate([(c["cand"] == np.arange(n)[:, None]).ravel() for c in cells]).astype(np.int8)
    if y.sum() < 5:
        return None
    return HistGradientBoostingClassifier(**HGB).fit(X, y)


def decodes(model, cell, U, n, params):
    """{arm_param: pred} for the requested (arm, value) pairs."""
    p = model.predict_proba(cell["X"].reshape(-1, len(FEATS200)))[:, 1].reshape(n, M200) if model else np.zeros((n, M200))
    best = p.argmax(1)
    rows = np.arange(n)
    out = {}
    for arm, v in params:
        if arm == "gate_alone":
            pred = cell["pred"].copy()
            on = p[rows, best] > v
            pred[on] = cell["cand"][rows[on], best[on]]
        else:
            R = cell["R"].copy()
            cur = R[rows[:, None], cell["cand"]]
            R[rows[:, None], cell["cand"]] = np.maximum(cur, v * p * R.max(1, keepdims=True))
            R /= R.sum(1, keepdims=True)
            pred = decode_mbr(R, U)
            out[("rec100", arm, v)] = (np.argpartition(-R, 100, 1)[:, :100] == rows[:, None]).any(1)
        out[(arm, v)] = pred
    return out


GRID = [("gate_alone", t) for t in THRS] + [("gate_insert", w) for w in WS]


def run_fold(f):
    ctx = fold_context(f)
    n, ids, U = ctx["n"], ctx["ids"], ctx["utility"]
    memo = open_memo(f)
    truth = np.arange(n)
    cells = {(m, j): load(f, m, j) for m in MICE for j in range(3)}
    score = lambda pred: np.asarray(eval_ocf_closed_bank(ids[pred], ids[truth], ctx["pix"], memo, n_workers=N_WORKERS), np.float32)
    ctrl_sc = {k: score(c["pred"]) for k, c in cells.items()}
    final = {arm: {} for arm in ("gate_alone", "gate_insert")}
    chosen = {}
    rec_new = {}
    for j in range(3):
        tr = [i for i in range(3) if i != j]
        gain = {g: {m: 0.0 for m in MICE} for g in GRID}
        for i in tr:                                                    # inner LOSO on the training sessions
            model = fit([cells[(m, k)] for m in MICE for k in tr if k != i], n)
            for m in MICE:
                for g, pred in decodes(model, cells[(m, i)], U, n, GRID).items():
                    if g[0] == "rec100":
                        continue
                    gain[g][m] += float((score(pred) - ctrl_sc[(m, i)]).mean())
        model = fit([cells[(m, k)] for m in MICE for k in tr], n)
        for arm in final:
            opts = [g for g in GRID if g[0] == arm]
            g = max(opts, key=lambda g: (min(gain[g].values()), sum(gain[g].values())))
            chosen[f"b{j}|{arm}"] = dict(value=g[1], inner_gain=gain[g])
            for m in MICE:
                d = decodes(model, cells[(m, j)], U, n, [g])
                final[arm][(m, j)] = d[g]
                rec_new[(arm, m, j)] = d.get(("rec100", *g))
        log(f"f{f} session block {j}: chosen " + ", ".join(f"{a} {chosen[f'b{j}|{a}']['value']} (inner "
                                                       f"{ {m: round(v, 3) for m, v in chosen[f'b{j}|{a}']['inner_gain'].items()} })" for a in final))
    res = dict(chosen=chosen, arms={}, ctrl={})
    for m in MICE:
        with np.load(EXP70 / f"f{f}_{m}.npz") as z:
            np.testing.assert_allclose(np.concatenate([ctrl_sc[(m, j)] for j in range(3)]), z["score"], atol=1e-3)
    rec100 = {m: float(np.mean([(np.argsort(-cells[(m, j)]["R"], 1)[:, :100] == truth[:, None]).any(1).mean() for j in range(3)])) for m in MICE}
    ceil = {m: float(np.mean([(cells[(m, j)]["cand"] == truth[:, None]).any(1).mean() for j in range(3)])) for m in MICE}
    res["ctrl"] = {m: dict(ocf=float(np.concatenate([ctrl_sc[(m, j)] for j in range(3)]).mean()),
                           top1_recall=float(np.mean([(cells[(m, j)]["pred"] == truth).mean() for j in range(3)])),
                           top100_recall=rec100[m], stroke_outside_ceiling=ceil[m]) for m in MICE}
    for arm, P in final.items():
        sc = {m: np.concatenate([score(P[(m, j)]) for j in range(3)]) for m in MICE}
        e = {m: stats(sc[m], np.concatenate([ctrl_sc[(m, j)] for j in range(3)]), n, seed=200 + f) for m in MICE}
        both_c = np.concatenate([sc[m] for m in MICE])
        both_0 = np.concatenate([ctrl_sc[(m, j)] for m in MICE for j in range(3)])
        e["both"] = stats(both_c, both_0, n, seed=200 + f)
        hit = {m: float(np.mean([(P[(m, j)] == truth).mean() for j in range(3)])) for m in MICE}
        changed = {m: int(sum((P[(m, j)] != cells[(m, j)]["pred"]).sum() for j in range(3))) for m in MICE}
        res["arms"][arm] = {k: dict(delta=v["candidate"] - v["control"], z=v.get("z"), ocf=v["candidate"]) for k, v in e.items()}
        res["arms"][arm]["hit"] = hit
        res["arms"][arm]["changed"] = changed
        if arm == "gate_insert":
            res["arms"][arm]["top100_recall"] = {m: float(np.mean([rec_new[(arm, m, j)].mean() for j in range(3)])) for m in MICE}
        log(f"f{f} {arm}: both {e['both']['candidate'] - e['both']['control']:+.3f} z {e['both'].get('z', 0):.2f} | "
            f"m1 {res['arms'][arm]['mice1']['delta']:+.3f} m2 {res['arms'][arm]['mice2']['delta']:+.3f} | hit {hit} "
            f"(ctrl {[res['ctrl'][m]['top1_recall'] for m in MICE]}) | changed {changed}")
    log(f"f{f} ctrl: {res['ctrl']}")
    return res


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rep = dict(experiment="EXP200_T3_STROKE_GATE", retriever=G_SRC, m_candidates=M200, grid=GRID, hgb=HGB,
               feats=FEATS200, ALLOW_KAGGLE_SUBMIT=False)
    rep["folds"] = {f: run_fold(f) for f in (0, 1)}
    rep["verdict"] = {}
    for arm in ("gate_alone", "gate_insert"):
        r = [rep["folds"][f]["arms"][arm] for f in (0, 1)]
        ok = all(x["both"]["delta"] > 0 and (x["both"]["z"] or 0) >= 1.5 and min(x["mice1"]["delta"], x["mice2"]["delta"]) >= -0.5
                 for x in r)
        rep["verdict"][arm] = "PASS_BOTH_FOLDS" if ok else "FAIL"
    rep["wall_min"] = round((time.time() - t0) / 60, 1)
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=1, default=float))
    log(f"verdict {rep['verdict']} ({rep['wall_min']} min)")


if __name__ == "__main__":
    main()
