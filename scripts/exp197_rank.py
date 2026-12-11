"""EXP197 stage RANK: train the T2 top-K reranker on CV training days and read the arms (see run_exp197_*)."""
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts.run_exp197_t2_topk_reranker import FEATS, OUT_NAME, log
import scripts.run_exp168_t2_self_train as e168
from siclink.exp121_core.common import MASTER, RUNS, exact_png, fold_ctx, make_memo, util_t2
from siclink.paired_gate import paired_sample_bootstrap_z

MICE = ("mice1", "mice2")
G = 2408
KS = (20, 50)
ALPHAS = (0.25, 0.5, 1.0, 2.0)
ARMS = (["rr_K50_argmax"] + [f"rr_K{k}_mbr" for k in KS] + [f"rr_K{k}_a{a:g}" for k in KS for a in ALPHAS])
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
           early_stopping=False, random_state=197)


def load_cell(f, name):
    d = RUNS / OUT_NAME / "cells" / f"f{f}"
    with np.load(d / f"{name}.npz") as z:
        assert list(z["feats"]) == FEATS
        return dict(cand=z["cand"].astype(np.int64), X=z["X"].astype(np.float32), pred=z["pred"].astype(np.int64),
                    L=np.load(d / f"{name}_L192.npy"))


def xy(cells):
    X = np.concatenate([c["X"].reshape(-1, len(FEATS)) for c in cells])
    y = np.concatenate([(c["cand"] == np.arange(G)[:, None]).ravel() for c in cells]).astype(np.int8)
    return X, y


def fit(cells):
    X, y = xy(cells)
    return HistGradientBoostingClassifier(**HGB).fit(X, y)


def softmax(s):
    s = s - s.max(1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(1, keepdims=True)


def decode_arms(model, cell, U):
    cand, L = cell["cand"], cell["L"]
    s = model.decision_function(cell["X"].reshape(-1, len(FEATS))).reshape(G, -1)
    out = {"ctrl": cell["pred"], "rr_K50_argmax": cand[np.arange(G), s.argmax(1)]}
    scale = float(np.median(L.std(1)))
    rows = np.arange(G)[:, None]
    for k in KS:
        q = softmax(s[:, :k])
        Q = np.zeros((G, G), np.float32)
        Q[rows, cand[:, :k]] = q
        out[f"rr_K{k}_mbr"] = (Q @ U.T).argmax(1)
        zk = s[:, :k]
        zk = (zk - zk.mean(1, keepdims=True)) / np.maximum(zk.std(1, keepdims=True), 1e-6)
        bonus = np.repeat(zk.min(1, keepdims=True), G, 1)
        bonus[rows, cand[:, :k]] = zk
        for a in ALPHAS:
            out[f"rr_K{k}_a{a:g}"] = e168.mbr((L + a * scale * bonus).astype(np.float32), U)[1]
    return out


def score_cell(preds, ids, pix, memo):
    return {a: exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS) for a, p in preds.items()}


def rank_main():
    t0 = time.time()
    folds = [int(x) for x in os.environ.get("FOLDS", "0,1").split(",")]
    out = RUNS / OUT_NAME
    rep = dict(experiment="EXP197_T2_TOPK_RERANKER", arms=ARMS, hgb=HGB, feats=FEATS, folds={}, ALLOW_KAGGLE_SUBMIT=False)
    vec = {}
    for f in folds:
        ctx = fold_ctx(f)
        ids, pix = ctx["ids"], ctx["pix"]
        U = util_t2(f)
        memo = make_memo(f"t2_f{f}_run2b", [MASTER / f"memo_t2_f{f}_run2.npz"])
        ref = json.loads((out / "cells" / f"f{f}" / "ref192.json").read_text())
        inner = {(m, v): load_cell(f, f"inner_{m}_v{v}") for m in MICE for v in range(3)}
        fr = dict(inner={}, outer={}, recall={}, hit={})
        # ---------------- inner: leave one source day out (both mice)
        sc_in = {}
        for v in range(3):
            model = fit([inner[(m, w)] for m in MICE for w in range(3) if w != v])
            for m in MICE:
                preds = decode_arms(model, inner[(m, v)], U)
                sc = score_cell(preds, ids, pix, memo)
                if f"tta_shift5|{m}|v{v}" in ref:
                    assert abs(sc["ctrl"].mean() - ref[f"tta_shift5|{m}|v{v}"]) < 1e-3, (m, v, sc["ctrl"].mean())
                sc_in[(m, v)] = {a: float(x.mean()) for a, x in sc.items()}
                fr["hit"][f"inner|{m}|v{v}"] = {a: float((p == np.arange(G)).mean()) for a, p in preds.items()}
                log(f"f{f} inner {m} v{v}: ctrl {sc_in[(m, v)]['ctrl']:.3f} " +
                    " ".join(f"{a} {sc_in[(m, v)][a] - sc_in[(m, v)]['ctrl']:+.3f}" for a in ARMS))
        gain = {a: {m: float(np.mean([sc_in[(m, v)][a] - sc_in[(m, v)]["ctrl"] for v in range(3)])) for m in MICE}
                for a in ARMS}
        pooled = {a: float(np.mean(list(gain[a].values()))) for a in ARMS}
        sel = max(ARMS, key=lambda a: (min(gain[a].values()), pooled[a]))
        advance = pooled[sel] > 0 and min(gain[sel].values()) >= 0
        fr["inner"] = dict(gain_per_mouse=gain, gain_pooled=pooled, selected=sel, advance=advance)
        log(f"f{f} inner selected {sel} pooled {pooled[sel]:+.3f} {gain[sel]} advance={advance}")
        # ---------------- outer: train on all inner cells, read once
        model = fit(list(inner.values()))
        for m in MICE:
            cell = load_cell(f, f"outer_{m}")
            truth = np.arange(G)
            fr["recall"][m] = {k: float((cell["cand"][:, :k] == truth[:, None]).any(1).mean()) for k in (1, 5, 20, 50)}
            preds = decode_arms(model, cell, U)
            sc = score_cell(preds, ids, pix, memo)
            if f"outer|{m}" in ref:
                assert abs(sc["ctrl"].mean() - ref[f"outer|{m}"]) < 1e-3, (m, sc["ctrl"].mean(), ref[f"outer|{m}"])
            for a in ["ctrl", *ARMS]:
                vec[(f, m, a)] = sc[a]
            fr["outer"][m] = {a: float(x.mean()) for a, x in sc.items()}
            fr["hit"][f"outer|{m}"] = {a: float((p == truth).mean()) for a, p in preds.items()}
            log(f"f{f} outer {m}: ctrl {fr['outer'][m]['ctrl']:.3f} hit {100 * fr['hit'][f'outer|{m}']['ctrl']:.2f}% | " +
                " ".join(f"{a} {fr['outer'][m][a] - fr['outer'][m]['ctrl']:+.3f}/{100 * fr['hit'][f'outer|{m}'][a]:.2f}%"
                         for a in ARMS) + f" | recall {fr['recall'][m]}")
        fr["vs_ctrl"] = {}
        for a in ARMS:
            cand = np.concatenate([vec[(f, m, a)] for m in MICE])
            ctrl = np.concatenate([vec[(f, m, "ctrl")] for m in MICE])
            fr["vs_ctrl"][a] = dict(per_mouse={m: fr["outer"][m][a] - fr["outer"][m]["ctrl"] for m in MICE},
                                    both=float((cand - ctrl).mean()), **paired_sample_bootstrap_z(cand, ctrl, seed=197 + f))
        fr["selected"] = sel
        rep["folds"][f] = fr
        log(f"f{f} outer selected {sel}: {fr['vs_ctrl'][sel]['both']:+.3f} z {fr['vs_ctrl'][sel].get('z', 0):.2f} "
            f"{fr['vs_ctrl'][sel]['per_mouse']}")
    # ---------------- rule 1 (selected arm per fold, pooled over folds)
    cand = np.concatenate([vec[(f, m, rep["folds"][f]["selected"])] for f in folds for m in MICE])
    ctrl = np.concatenate([vec[(f, m, "ctrl")] for f in folds for m in MICE])
    pz = paired_sample_bootstrap_z(cand, ctrl, seed=1970)
    worst = min(rep["folds"][f]["vs_ctrl"][rep["folds"][f]["selected"]]["per_mouse"][m] for f in folds for m in MICE)
    inner_ok = all(rep["folds"][f]["inner"]["advance"] for f in folds)
    outer_ok = all(rep["folds"][f]["vs_ctrl"][rep["folds"][f]["selected"]]["both"] > 0 for f in folds)
    rep["rule1"] = dict(pooled=float((cand - ctrl).mean()), z=pz.get("z"), worst_mouse=worst, inner_ok=inner_ok,
                        outer_ok=outer_ok)
    rep["rule1"]["pass"] = bool(rep["rule1"]["pooled"] > 0 and (pz.get("z") or 0) >= 1.5 and worst >= -0.5
                                and inner_ok and outer_ok)
    rep["pooled_fixed_arm"] = {}
    for a in ARMS:
        c2 = np.concatenate([vec[(f, m, a)] for f in folds for m in MICE])
        rep["pooled_fixed_arm"][a] = dict(delta=float((c2 - ctrl).mean()), **paired_sample_bootstrap_z(c2, ctrl, seed=1971))
    rep["wall_s"] = time.time() - t0
    (out / f"REPORT_rank_f{''.join(map(str, folds))}.json").write_text(json.dumps(rep, indent=1, default=float))
    np.savez_compressed(out / f"outer_per_sample_f{''.join(map(str, folds))}.npz",
                        **{f"f{f}_{m}_{a}": x for (f, m, a), x in vec.items()})
    log(f"rule1: {rep['rule1']} ({rep['wall_s'] / 60:.1f} min)")
