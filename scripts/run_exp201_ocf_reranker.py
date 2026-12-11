"""EXP201 — OCF-target top-K reranker (T2 on EXP197 cells; T3 on EXP199 cells via TASK=t3).

Instead of identity, the ranker regresses the OCF the row would earn if candidate c were output:
target(r, c) = U[c, truth_r] (utility matrix = official OCF between glyph pairs, U[pred, truth]).
Model: HistGradientBoostingRegressor on the EXP197 (T2, 26 features) / EXP199 (T3, 30 features) candidate features.
Candidates = top-50 by shipped expected utility E (E is feature 0, same OCF scale as the target).
Arms: ocf_argmax (argmax predicted OCF over the top-50), fused_a{a}: a * pred + (1 - a) * E, a in .25/.5/.75.
Protocol (as EXP197 / EXP199):
  T2: per fold, inner = leave one source day out of the 6 inner cells, maxmin selection, advance if pooled > 0 and
      both mice >= 0; outer = train on all 6 inner cells, read the 2 outer cells once; rule 1 pooled over FOLDS.
  T3: f0 = leave-one-session-out selection, f1 = one read of the selected arm.
Local only. ALLOW_KAGGLE_SUBMIT = False.
Usage: TASK=t2 FOLDS=0,1 python scripts/run_exp201_ocf_reranker.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TASK = os.environ.get("TASK", "t2")
ALPHAS = (0.25, 0.5, 0.75)
ARMS = ["ocf_argmax"] + [f"fused_a{a:g}" for a in ALPHAS]
HGB = dict(loss="squared_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
           l2_regularization=1.0, early_stopping=False, random_state=201)
MICE = ("mice1", "mice2")
OUT = ROOT / "runs" / f"exp201_ocf_reranker_{TASK}"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e201] {msg}", flush=True)


def fit(cells, U):
    X = np.concatenate([c["X"].reshape(-1, c["X"].shape[-1]) for c in cells])
    y = np.concatenate([U[c["cand"], np.arange(len(c["cand"]))[:, None]].ravel() for c in cells]).astype(np.float32)
    return HistGradientBoostingRegressor(**HGB).fit(X, y)


def decode(model, cell):
    n, k, d = cell["X"].shape
    pred = model.predict(cell["X"].reshape(-1, d)).reshape(n, k)
    e = cell["X"][:, :, 0]
    rows = np.arange(n)
    out = {"ctrl": cell["pred"], "ocf_argmax": cell["cand"][rows, pred.argmax(1)]}
    for a in ALPHAS:
        out[f"fused_a{a:g}"] = cell["cand"][rows, (a * pred + (1 - a) * e).argmax(1)]
    return out, pred


def oracle_ceiling(cell, U):
    """OCF of the best candidate among the top-50 (the most a top-50 reranker could get)."""
    n = len(cell["cand"])
    return U[cell["cand"], np.arange(n)[:, None]].max(1)


# ------------------------------------------------------------------------------------------------ T2
def run_t2():
    from scripts.exp197_rank import load_cell
    from siclink.exp121_core.common import MASTER, exact_png, fold_ctx, make_memo, util_t2
    from siclink.paired_gate import paired_sample_bootstrap_z
    folds = [int(x) for x in os.environ.get("FOLDS", "0,1").split(",")]
    rep = dict(experiment="EXP201_T2_OCF_RERANKER", arms=ARMS, hgb=HGB, folds={}, ALLOW_KAGGLE_SUBMIT=False)
    vec = {}
    for f in folds:
        ctx = fold_ctx(f)
        ids, pix = ctx["ids"], ctx["pix"]
        G = len(ids)
        U = util_t2(f)
        memo = make_memo(f"t2_f{f}_run2b", [MASTER / f"memo_t2_f{f}_run2.npz"])
        sc = lambda p: exact_png(ids[p], ids, pix, memo, n_workers=3)
        inner = {(m, v): load_cell(f, f"inner_{m}_v{v}") for m in MICE for v in range(3)}
        fr = dict(inner={}, outer={}, hit={}, ceiling={})
        g_in = {a: {m: [] for m in MICE} for a in ARMS}
        for v in range(3):
            model = fit([inner[(m, w)] for m in MICE for w in range(3) if w != v], U)
            for m in MICE:
                preds, _ = decode(model, inner[(m, v)])
                s = {a: sc(p).mean() for a, p in preds.items()}
                for a in ARMS:
                    g_in[a][m].append(float(s[a] - s["ctrl"]))
                log(f"f{f} inner {m} v{v}: ctrl {s['ctrl']:.3f} " + " ".join(f"{a} {s[a] - s['ctrl']:+.3f}" for a in ARMS))
        gain = {a: {m: float(np.mean(g_in[a][m])) for m in MICE} for a in ARMS}
        pooled = {a: float(np.mean(list(gain[a].values()))) for a in ARMS}
        sel = max(ARMS, key=lambda a: (min(gain[a].values()), pooled[a]))
        adv = pooled[sel] > 0 and min(gain[sel].values()) >= 0
        fr["inner"] = dict(gain=gain, pooled=pooled, selected=sel, advance=adv)
        log(f"f{f} inner selected {sel} pooled {pooled[sel]:+.3f} {gain[sel]} advance={adv}")
        model = fit(list(inner.values()), U)
        for m in MICE:
            cell = load_cell(f, f"outer_{m}")
            preds, _ = decode(model, cell)
            s = {a: sc(p) for a, p in preds.items()}
            for a in ["ctrl", *ARMS]:
                vec[(f, m, a)] = s[a]
            fr["ceiling"][m] = float(oracle_ceiling(cell, U).mean())
            fr["outer"][m] = {a: float(x.mean()) for a, x in s.items()}
            fr["hit"][m] = {a: float((p == np.arange(G)).mean()) for a, p in preds.items()}
            log(f"f{f} outer {m}: ctrl {fr['outer'][m]['ctrl']:.3f} (U-ceiling@50 {fr['ceiling'][m]:.2f}) | " +
                " ".join(f"{a} {fr['outer'][m][a] - fr['outer'][m]['ctrl']:+.3f}/hit {100 * fr['hit'][m][a]:.2f}%" for a in ARMS)
                + f" | ctrl hit {100 * fr['hit'][m]['ctrl']:.2f}%")
        fr["vs_ctrl"] = {}
        for a in ARMS:
            c = np.concatenate([vec[(f, m, a)] for m in MICE])
            b = np.concatenate([vec[(f, m, "ctrl")] for m in MICE])
            fr["vs_ctrl"][a] = dict(per_mouse={m: fr["outer"][m][a] - fr["outer"][m]["ctrl"] for m in MICE},
                                    both=float((c - b).mean()), **paired_sample_bootstrap_z(c, b, seed=201 + f))
        log(f"f{f} outer selected {sel}: {fr['vs_ctrl'][sel]['both']:+.3f} z {fr['vs_ctrl'][sel].get('z', 0):.2f}")
        rep["folds"][f] = fr
    c = np.concatenate([vec[(f, m, rep["folds"][f]["inner"]["selected"])] for f in folds for m in MICE])
    b = np.concatenate([vec[(f, m, "ctrl")] for f in folds for m in MICE])
    pz = paired_sample_bootstrap_z(c, b, seed=2010)
    worst = min(rep["folds"][f]["vs_ctrl"][rep["folds"][f]["inner"]["selected"]]["per_mouse"][m] for f in folds for m in MICE)
    r1 = dict(pooled=float((c - b).mean()), z=pz.get("z"), worst_mouse=worst,
              inner_ok=all(rep["folds"][f]["inner"]["advance"] for f in folds),
              outer_ok=all(rep["folds"][f]["vs_ctrl"][rep["folds"][f]["inner"]["selected"]]["both"] > 0 for f in folds))
    r1["pass"] = bool(r1["pooled"] > 0 and (r1["z"] or 0) >= 1.5 and worst >= -0.5 and r1["inner_ok"] and r1["outer_ok"])
    rep["rule1"] = r1
    rep["pooled_fixed_arm"] = {}
    for a in ARMS:
        c2 = np.concatenate([vec[(f, m, a)] for f in folds for m in MICE])
        rep["pooled_fixed_arm"][a] = dict(delta=float((c2 - b).mean()), **paired_sample_bootstrap_z(c2, b, seed=2011))
    return rep, folds


# ------------------------------------------------------------------------------------------------ T3
def run_t3():
    from scripts.exp199_rank import load
    from scripts.run_exp166_t3_hungarian import EXP70, fold_context, open_memo, stats
    from scripts.exp70_union_reranker import eval_ocf_closed_bank
    rep = dict(experiment="EXP201_T3_OCF_RERANKER", arms=ARMS, hgb=HGB, folds={}, ALLOW_KAGGLE_SUBMIT=False)
    for f in (0, 1):
        ctx = fold_context(f)
        n, ids, U = ctx["n"], ctx["ids"], ctx["utility"]
        memo = open_memo(f)
        truth = np.arange(n)
        cells = {(m, j): load(f, m, j) for m in MICE for j in range(3)}
        sc = {}
        hit = {}
        for j in range(3):
            model = fit([cells[(m, i)] for m in MICE for i in range(3) if i != j], U)
            for m in MICE:
                preds, _ = decode(model, cells[(m, j)])
                for a, p in preds.items():
                    sc[(m, j, a)] = np.asarray(eval_ocf_closed_bank(ids[p], ids[truth], ctx["pix"], memo, n_workers=4), np.float32)
                    hit[(m, j, a)] = float((p == truth).mean())
                log(f"f{f} {m} b{j}: ctrl {sc[(m, j, 'ctrl')].mean():.3f} " +
                    " ".join(f"{a} {sc[(m, j, a)].mean() - sc[(m, j, 'ctrl')].mean():+.3f}" for a in ARMS))
        for m in MICE:
            with np.load(EXP70 / f"f{f}_{m}.npz") as z:
                np.testing.assert_allclose(np.concatenate([sc[(m, j, "ctrl")] for j in range(3)]), z["score"], atol=1e-3)
        fr = {}
        for a in ARMS:
            cat = lambda arm, ms: np.concatenate([sc[(m, j, arm)] for m in ms for j in range(3)])
            e = {m: stats(cat(a, [m]), cat("ctrl", [m]), n, seed=201 + f) for m in MICE}
            e["both"] = stats(cat(a, MICE), cat("ctrl", MICE), n, seed=201 + f)
            fr[a] = {k: dict(delta=v["candidate"] - v["control"], z=v.get("z")) for k, v in e.items()}
            fr[a]["hit"] = {m: float(np.mean([hit[(m, j, a)] for j in range(3)])) for m in MICE}
            log(f"f{f} {a}: m1 {fr[a]['mice1']['delta']:+.3f} m2 {fr[a]['mice2']['delta']:+.3f} both {fr[a]['both']['delta']:+.3f} "
                f"z {fr[a]['both']['z']:.2f} hit {fr[a]['hit']}")
        fr["ctrl_hit"] = {m: float(np.mean([hit[(m, j, 'ctrl')] for j in range(3)])) for m in MICE}
        fr["ceiling"] = {m: float(np.mean([oracle_ceiling(cells[(m, j)], U).mean() for j in range(3)])) for m in MICE}
        rep["folds"][f] = fr
    r0, r1 = rep["folds"][0], rep["folds"][1]
    sel = max(ARMS, key=lambda a: (min(r0[a]["mice1"]["delta"], r0[a]["mice2"]["delta"]), r0[a]["both"]["delta"]))
    adv = r0[sel]["both"]["delta"] > 0 and min(r0[sel]["mice1"]["delta"], r0[sel]["mice2"]["delta"]) >= 0
    v = r1[sel]
    worst = min(v["mice1"]["delta"], v["mice2"]["delta"])
    rep["selected"] = sel
    rep["verdict"] = ("KILL_F0" if not adv else "PASS" if v["both"]["delta"] > 0 and (v["both"]["z"] or 0) >= 1.5 and worst >= -0.5
                      else "KILL_F1")
    return rep, [0, 1]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rep, folds = run_t2() if TASK == "t2" else run_t3()
    rep["wall_min"] = round((time.time() - t0) / 60, 1)
    (OUT / f"REPORT_f{''.join(map(str, folds))}.json").write_text(json.dumps(rep, indent=1, default=float))
    log(f"done: {rep.get('rule1', rep.get('verdict'))} ({rep['wall_min']} min)")


if __name__ == "__main__":
    main()
