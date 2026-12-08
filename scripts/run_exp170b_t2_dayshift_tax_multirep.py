#!/usr/bin/env python3
"""EXP170b — T2 day-shift tax with multi-repeat queries (closer to the T2 test format).

Same fixed identifier as EXP170 (time-bank Anscombe features, diagonal Gaussian, shipped T2 decode,
exact PNG OCF). A 4-repeat-mean query leaves no same-day repeats for templates, so:
  2-rep query (held-out reps 2,3 averaged) with matched 2-trial templates:
    SAME_2      held-out day reps 0,1
    CROSS1_2    the last train day, reps 0,1
    CROSS3_9    3 train days x reps 0-2
    CROSS3_9C   CROSS3_9 with label-free per-day centre/scale (every day by its own all-trial stats)
  4-rep query (all held-out reps averaged; exactly the T2 test format), cross-day only:
    Q4_CROSS3_9, Q4_CROSS3_9C
Query noise: diagonal variance of a k-trial mean = var/k, plus template-mean variance var/n.

Usage: FOLDS="0 1" python scripts/run_exp170b_t2_dayshift_tax_multirep.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np

from scripts.exp32_expected_ocf import posterior
from scripts.run_exp170_t2_dayshift_tax import center, feats
from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, load_train, make_memo, util_t2
from siclink.paired_gate import paired_sample_bootstrap_z

OUT = RUNS / "exp170b_t2_dayshift_tax_multirep"
TAU = 0.17


def gauss_ll(q, kq, templ):
    T = np.concatenate(templ, 1)
    n = T.shape[1]
    mu = T.mean(1)
    var = ((T - mu[:, None]) ** 2).sum((0, 1)) / (T.shape[0] * (n - 1))
    w = 1 / np.maximum(var * (1 / kq + 1 / n), 1e-4)
    L = q * w @ mu.T - 0.5 * ((mu ** 2) @ w)[None, :] - 0.5 * ((q ** 2) @ w)[:, None]
    return L.astype(np.float32)


def run_fold(fold):
    t0 = time.time()
    ctx = fold_ctx(fold)
    ids, pix = ctx["ids"], ctx["pix"]
    n = len(ids)
    assert n == 2408
    U2 = util_t2(fold)
    memo = make_memo(f"exp170b_t2_f{fold}", [ROOT / f".cache_tmp/exp96_native/png_t2_f{fold}.npz"])
    rep = dict(fold=fold, heldout=ctx["heldout_session"], mice={})
    scores = {}
    for mouse in MICE:
        tr = [load_train(mouse, s)[0][ids] for s in ctx["train_sessions"]]
        ho = load_train(mouse, ctx["heldout_session"])[0][ids]
        profile = np.concatenate([x[:, :3].reshape(-1, *x.shape[-2:]) for x in tr]).astype(np.float32).mean(0)
        Ftr = [feats(x, profile) for x in tr]
        Fho = feats(ho, profile)
        Ctr, Cho = [center(f) for f in Ftr], center(Fho)
        q2, c2 = Fho[:, 2:4].mean(1), Cho[:, 2:4].mean(1)
        q4, c4 = Fho.mean(1), Cho.mean(1)
        arms = {
            "SAME_2": (q2, 2, [Fho[:, :2]]),
            "CROSS1_2": (q2, 2, [Ftr[-1][:, :2]]),
            "CROSS3_9": (q2, 2, [f[:, :3] for f in Ftr]),
            "CROSS3_9C": (c2, 2, [f[:, :3] for f in Ctr]),
            "Q4_CROSS3_9": (q4, 4, [f[:, :3] for f in Ftr]),
            "Q4_CROSS3_9C": (c4, 4, [f[:, :3] for f in Ctr]),
        }
        rep["mice"][mouse] = {}
        for name, (q, kq, templ) in arms.items():
            L = gauss_ll(q, kq, templ)
            rank = (L > L[np.arange(n), np.arange(n)][:, None]).sum(1)
            pred = np.argmax(posterior(L, TAU) @ U2.T, 1)
            sc = exact_png(ids[pred], ids, pix, memo)
            scores[(mouse, name)] = sc
            rep["mice"][mouse][name] = dict(exact_ocf=float(sc.mean()), top1_pct=float((rank == 0).mean() * 100),
                                            top20_pct=float((rank < 20).mean() * 100), median_rank=float(np.median(rank)))
            print(f"[{time.time() - t0:5.0f}s] f{fold} {mouse} {name}: {rep['mice'][mouse][name]}", flush=True)
    rep["pooled"] = {}
    for name in rep["mice"]["mice1"]:
        a = np.concatenate([scores[(m, name)] for m in MICE])
        ref = "SAME_2" if not name.startswith("Q4_") else "Q4_CROSS3_9"
        rep["pooled"][name] = dict(exact_ocf=float(a.mean()), ref=ref,
                                   gap=None if name == ref else paired_sample_bootstrap_z(
                                       a, np.concatenate([scores[(m, ref)] for m in MICE]), seed=170))
    return rep


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    folds = [int(f) for f in os.environ.get("FOLDS", "0 1").split()]
    out = {f"f{f}": run_fold(f) for f in folds}
    (OUT / "REPORT.json").write_text(json.dumps(dict(experiment="EXP170B_T2_DAYSHIFT_TAX_MULTIREP", folds=out), indent=1))


if __name__ == "__main__":
    main()
