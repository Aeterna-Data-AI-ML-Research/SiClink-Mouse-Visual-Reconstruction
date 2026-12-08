#!/usr/bin/env python3
"""EXP170 — T2 day-shift tax diagnostic (fold 0, held-out session4). Diagnostic only, no package.

Question: how much identification accuracy is lost because the templates come from OTHER days than the
query day? T2 test queries come from an unseen day (session5), so this "tax" bounds what any drift fix can win.

One identifier for every arm, so the arms differ ONLY in where the templates come from:
  features  = time_bank smoothed counts (latency-aligned to the train-day profile), Anscombe, U*8 dims
  score     = diagonal-Gaussian log-likelihood of a single query trial against per-glyph template means;
              variance = pooled within-glyph variance of that arm's template trials, inflated by (1 + 1/n)
  decode    = shipped T2 decode: argmax posterior(L, 0.17) @ U2.T, scored with exact PNG OCF (2,408 rows)
Queries: held-out day (session4) repeat 3, single trial, every one of the 2,408 seen glyphs.

Arms (template trials per glyph):
  SAME_3      held-out day, reps 0-2                       (3 trials, same day as the query)
  CROSS1_3    session3, reps 0-2                           (3 trials, one other day)
  CROSS3_3    rep 0 of sessions 1, 2, 3                    (3 trials, three other days)
  CROSS3_9    reps 0-2 of sessions 1, 2, 3                 (9 trials; T2_1's template set)
  CROSS3_9C   CROSS3_9 with per-day feature centering + per-day scale (label-free drift correction:
              each template day and the query day are centred/scaled by their own all-trial mean/std)
Deviation from the brief: this is a simplified, fixed identifier rather than the full T2_1 stack
(hooked view + time + matcher). The T2_1 stack cannot fit a single-day template set (its covariance and
GEVP steps need >= 2 source days), so the same-day arm would not be comparable. Report the gaps, not levels.

Usage: python scripts/run_exp170_t2_dayshift_tax.py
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
from scripts.exp50_temporal_filters import time_bank
from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, load_train, make_memo, util_t2
from siclink.paired_gate import paired_sample_bootstrap_z

FOLD = 0
OUT = RUNS / "exp170_t2_dayshift_tax"
TAU = 0.17


def feats(raw, profile):
    """raw (G,R,U,25) -> Anscombe smoothed time-bank features (G,R,U*8)."""
    _, sm = time_bank(raw.astype(np.float32), profile)
    G, R = raw.shape[:2]
    return (2 * np.sqrt(np.maximum(sm, 0) + 0.375)).reshape(G, R, -1).astype(np.float32)


def center(x):
    """Per-day label-free normalisation over all of that day's trials."""
    mu = x.mean((0, 1))
    sd = np.maximum(x.std((0, 1)), 1e-3)
    return (x - mu) / sd


def gauss_ll(q, templ):
    """q (G,D) single trials; templ list of (G,r,D) template trials -> (G,G) log-likelihood."""
    T = np.concatenate(templ, 1)                      # G, n, D
    n = T.shape[1]
    mu = T.mean(1)
    var = ((T - mu[:, None]) ** 2).sum((0, 1)) / (T.shape[0] * (n - 1))
    var = np.maximum(var * (1 + 1 / n), 1e-3)
    w = 1 / var
    # -0.5 * sum_d w_d (q_d - mu_gd)^2, expanded
    L = q * w @ mu.T - 0.5 * ((mu ** 2) @ w)[None, :] - 0.5 * ((q ** 2) @ w)[:, None]
    return L.astype(np.float32)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx = fold_ctx(FOLD)
    ids, pix = ctx["ids"], ctx["pix"]
    n = len(ids)
    assert n == 2408 and ctx["heldout_session"] == "session4"
    U2 = util_t2(FOLD)
    assert U2.shape == (n, n)
    memo = make_memo(f"exp170_t2_f{FOLD}", [ROOT / f".cache_tmp/exp96_native/png_t2_f{FOLD}.npz"])
    truth = ids
    rep = dict(experiment="EXP170_T2_DAYSHIFT_TAX", fold=FOLD, heldout=ctx["heldout_session"],
               query="heldout rep 3, single trial", tau=TAU, mice={})
    scores = {}
    for mouse in MICE:
        tr = [load_train(mouse, s)[0][ids] for s in ctx["train_sessions"]]
        ho = load_train(mouse, ctx["heldout_session"])[0][ids]
        profile = np.concatenate([x[:, :3].reshape(-1, *x.shape[-2:]) for x in tr]).astype(np.float32).mean(0)
        Ftr = [feats(x, profile) for x in tr]
        Fho = feats(ho, profile)
        q = Fho[:, 3]
        arms = {
            "SAME_3": (q, [Fho[:, :3]]),
            "CROSS1_3": (q, [Ftr[2][:, :3]]),
            "CROSS3_3": (q, [f[:, :1] for f in Ftr]),
            "CROSS3_9": (q, [f[:, :3] for f in Ftr]),
        }
        Ctr = [center(f) for f in Ftr]
        Cho = center(Fho)
        arms["CROSS3_9C"] = (Cho[:, 3], [f[:, :3] for f in Ctr])
        rep["mice"][mouse] = {}
        for name, (qq, templ) in arms.items():
            L = gauss_ll(qq, templ)
            top1 = float((L.argmax(1) == np.arange(n)).mean() * 100)
            rank = (L > L[np.arange(n), np.arange(n)][:, None]).sum(1)
            pred = np.argmax(posterior(L, TAU) @ U2.T, 1)
            sc = exact_png(ids[pred], truth, pix, memo)
            scores[(mouse, name)] = sc
            rep["mice"][mouse][name] = dict(exact_ocf=float(sc.mean()), top1_pct=top1,
                                            top20_pct=float((rank < 20).mean() * 100),
                                            median_rank=float(np.median(rank)))
            print(f"[{time.time() - t0:5.0f}s] {mouse} {name}: {rep['mice'][mouse][name]}", flush=True)
    names = list(rep["mice"]["mice1"])
    rep["pooled"] = {}
    for name in names:
        a = np.concatenate([scores[(m, name)] for m in MICE])
        b = np.concatenate([scores[(m, "SAME_3")] for m in MICE])
        rep["pooled"][name] = dict(exact_ocf=float(a.mean()),
                                   gap_vs_SAME_3=paired_sample_bootstrap_z(a, b, seed=169) if name != "SAME_3" else None)
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["pooled"], indent=1))


if __name__ == "__main__":
    main()
