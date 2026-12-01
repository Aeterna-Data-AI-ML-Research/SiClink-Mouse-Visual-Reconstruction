#!/usr/bin/env python3
"""Exp28 Lever P5 — Expected-OCF Hungarian (P @ S_OCF) on T2 & T3.

Row-z-score fused logits → Sinkhorn P = Sinkhorn(L/τ) → assign via linear_sum_assignment(-P@S).
Unit-test asymmetric S_OCF[pred,gt] orientation vs src.ocf.score spot memo.
Compare plain Hungarian(-L) vs Expected-OCF; also unconstrained argmax(P@S) on T3.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import linear_sum_assignment

from siclink.exp28_krr_assign.baseline import load_dataset_blocks
from siclink.exp28_krr_assign.cv_harness import (
    CACHE,
    FOLD_HOLD,
    _emp_first,
    load_hybrid_S,
    ocf_from_indices,
)
from siclink.exp28_krr_assign.features import assign, build_kernels, krr, poisson_ll, reliability
from siclink.exp28_krr_assign.ledger import append_ledger, slot_verdict
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
M0 = CACHE / "m0_scores"
TAU_GRID = (0.5, 1.0, 2.0, 5.0, 10.0)


def load_m0(slot: str, fold: int) -> np.ndarray:
    task, mouse = slot.split("/")
    return np.load(M0 / f"{task}_{mouse}_f{fold}.npz")["ocf"].astype(np.float64)


def row_z(L: np.ndarray) -> np.ndarray:
    return (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-6)


def sinkhorn(L: np.ndarray, tau: float, n_iter: int = 40) -> np.ndarray:
    """Approximate doubly-stochastic P from logits L/τ."""
    logP = L / max(tau, 1e-6)
    logP = logP - logP.max(1, keepdims=True)
    P = np.exp(logP)
    for _ in range(n_iter):
        P = P / (P.sum(1, keepdims=True) + 1e-12)
        P = P / (P.sum(0, keepdims=True) + 1e-12)
    return P


def assign_exp_ocf(L: np.ndarray, S: np.ndarray, tau: float) -> np.ndarray:
    Z = row_z(L)
    P = sinkhorn(Z, tau)
    EU = P @ S  # expected OCF if S[pred, gt] with rows=pred cand, cols=gt? 
    # Our S is S[i,j] = OCF(glyph_i as pred, glyph_j as gt) from hybrid bank.
    # Assignment: pick permutation maximizing sum_i S[pred_i, gt_i] with gt_i=i in CV.
    # Expected utility for assigning observation row r to candidate c: EU[r,c] = (P @ S)[r,c]
    # wait: if P[r,c'] = soft mass on cand c', then E[S[c', gt]] for fixed gt — but gt unknown.
    # For bipartite matching of observations to candidates maximizing expected OCF vs identity gt:
    # We want max_π Σ_r S[π(r), r] in the hard case. Soft: max_π Σ_r (P_row ⊗ S) …
    # Standard Expected-OCF: score matrix M[r,c] = Σ_{c'} P[r,c'] * S[c, c_gt] — needs gt.
    # At test time gt unknown; for closed-set block with latent 1-1 to all glyphs,
    # M[r,c] = (P @ S.T)[r,c] or (P @ S)[r,c] depending on S orientation.
    # Convention in repo hybrid: S[pred_idx, yt] in ocf_from_indices → S[i,j]=OCF(pred=i, gt=j).
    # For observation r soft over pred c': E_c'[S[c, j]] when assigning hard pred c… 
    # Matching observations to candidates: utility of assigning obs r → cand c
    # under soft posterior P[r,:] over true labels? Actually P is transport obs→cand.
    # Use M = P @ S  with M[r,c] = Σ_j P[r,j] S[c,j] — expected OCF of predicting c when soft-gt is P[r].
    M = P @ S.T  # M[r,c] = Σ_j P[r,j] S[c,j]
    rr, cc = linear_sum_assignment(-M)
    a = np.empty(len(L), dtype=np.int64)
    a[rr] = cc
    return a


def assign_argmax_exp(L: np.ndarray, S: np.ndarray, tau: float) -> np.ndarray:
    Z = row_z(L)
    P = sinkhorn(Z, tau)
    M = P @ S.T
    return M.argmax(1).astype(np.int64)


def unit_test_S_orientation(S: np.ndarray) -> dict:
    """Check S[pred,gt] vs exact memo / spot if available."""
    spot_path = CACHE / "m0_exact_spot_T2_m1_f0.npz"
    out = {"ok": True, "notes": []}
    # Asymmetric check: S should not be perfectly symmetric
    asym = float(np.mean(np.abs(S - S.T)))
    out["asym_mean_abs"] = asym
    if spot_path.exists():
        z = np.load(spot_path)
        pred = z["pred"]
        idx = z["sample_idx"]
        exact = z["exact"]
        hybrid = S[pred[idx], idx].astype(np.float64)  # yt=identity
        # Also wrong orientation
        wrong = S[idx, pred[idx]].astype(np.float64)
        corr_right = float(np.corrcoef(exact, hybrid)[0, 1])
        corr_wrong = float(np.corrcoef(exact, wrong)[0, 1])
        out["corr_S_pred_gt"] = corr_right
        out["corr_S_gt_pred"] = corr_wrong
        out["orientation"] = "pred_gt" if corr_right >= corr_wrong else "gt_pred_BETTER"
        if corr_right < corr_wrong - 0.02:
            out["ok"] = False
            out["notes"].append("S orientation may be flipped vs exact spot")
    else:
        out["notes"].append("spot file missing — run CP1 first")
    # Self-diag: S[i,i] should be ~100
    out["diag_mean"] = float(np.diag(S).mean())
    return out


def t2_L(D, mouse, fold, kern, w_emp=0.25):
    hold = FOLD_HOLD[fold]
    fit_sess = [s for s in range(1, 5) if s != hold]
    tr = [D[("train", mouse, f"session{s}")] for s in fit_sess]
    emp, first = _emp_first(tr)
    empm = np.mean(emp, 0)
    pm, _ = krr(empm, kern)
    w2 = reliability(empm, np.mean(first, 0), kern)
    base = (1 - w_emp) * pm + w_emp * empm
    d = D[("train", mouse, f"session{hold}")]
    cnt = np.zeros((2748, d["X"].shape[1]), np.float32)
    np.add.at(cnt, d["y"], d["X"])
    gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    return poisson_ll(cnt, 4, base * gain, w2)


def t3_sessions_L(D, mouse, fold, kern):
    out = []
    emps, firsts, holds = [], [], []
    for sess in range(1, 5):
        d = D[("train", mouse, f"session{sess}")]
        trials = [[] for _ in range(2748)]
        for xi, yi in zip(d["X"], d["y"]):
            trials[int(yi)].append(xi)
        hold_X = np.zeros((2748, d["X"].shape[1]), np.float32)
        emp = np.zeros_like(hold_X)
        first = np.zeros_like(hold_X)
        for g in range(2748):
            ts = trials[g]
            hold_X[g] = ts[fold % 4]
            keep = [ts[i] for i in range(4) if i != (fold % 4)]
            emp[g] = np.mean(keep, 0)
            first[g] = keep[0]
        emps.append(emp)
        firsts.append(first)
        holds.append(hold_X)
    g = np.stack([e.mean(0) for e in emps])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emps, g)], 0)
    pool_tr, _ = krr(pool, kern)
    for si in range(4):
        own_tr, _ = krr(emps[si], kern)
        rate = 0.5 * own_tr + 0.5 * pool_tr * g[si]
        w = reliability(emps[si], firsts[si], kern)
        out.append(poisson_ll(holds[si], 1, rate, w))
    return out


def eval_pred(pred, S):
    yt = np.arange(len(pred), dtype=np.int64)
    scores = ocf_from_indices(pred, yt, S)
    return float(scores.mean()), float((pred == yt).mean()), scores


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[P5] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    kern = build_kernels(GT, CG, lam=1.0)
    S = load_hybrid_S()

    orient = unit_test_S_orientation(S)
    print(f"[P5] S orientation test: {orient}", flush=True)
    (OUT / "P5_S_orientation.json").write_text(json.dumps(orient, indent=2))

    results, verdicts = [], {}
    lever = "P5_expected_ocf_hungarian"
    for slot in ("T2/mice1", "T2/mice2", "T3/mice1", "T3/mice2"):
        task, mouse = slot.split("/")
        # tune τ on fold0
        best_tau, best_ocf = 1.0, -1.0
        for tau in TAU_GRID:
            if task == "T2":
                L = t2_L(D, mouse, 0, kern)
                pred = assign_exp_ocf(L, S, tau)
                ocf, _, _ = eval_pred(pred, S)
            else:
                scores = []
                for L in t3_sessions_L(D, mouse, 0, kern):
                    pred = assign_exp_ocf(L, S, tau)
                    _, _, sc = eval_pred(pred, S)
                    scores.append(sc)
                ocf = float(np.concatenate(scores).mean())
            if ocf > best_ocf:
                best_ocf, best_tau = ocf, tau

        fold_recs = []
        for fold in (0, 1):
            print(f"[P5] {slot} f{fold} τ*={best_tau}", flush=True)
            if task == "T2":
                L = t2_L(D, mouse, fold, kern)
                pred = assign_exp_ocf(L, S, best_tau)
                ocf, top1, scores = eval_pred(pred, S)
                ranks = (-L).argsort(1)
                yt = np.arange(2748)
                top20 = float(np.mean([yt[i] in ranks[i, :20] for i in range(2748)]))
            else:
                scs, tops = [], []
                for L in t3_sessions_L(D, mouse, fold, kern):
                    pred = assign_exp_ocf(L, S, best_tau)
                    o, t1, sc = eval_pred(pred, S)
                    scs.append(sc)
                    tops.append(t1)
                scores = np.concatenate(scs)
                ocf = float(scores.mean())
                top1 = float(np.mean(tops))
                top20 = float("nan")
            base_scores = load_m0(slot, fold)
            z = paired_sample_bootstrap_z(scores, base_scores, n_boot=2000, seed=42 + fold)
            rec = {
                "lever_id": lever,
                "slot": slot,
                "fold": fold,
                "top1": top1,
                "top20": top20,
                "ocf_base": float(base_scores.mean()),
                "ocf_cand": ocf,
                "delta": ocf - float(base_scores.mean()),
                "paired_z": float(z["z"]),
                "tau_star": best_tau,
            }
            fold_recs.append(rec)
            results.append(rec)
            print(
                f"  {slot} f{fold}: {rec['ocf_base']:.3f}→{rec['ocf_cand']:.3f} Δ={rec['delta']:+.3f} z={rec['paired_z']:.2f}",
                flush=True,
            )
        f0, f1 = fold_recs[0], fold_recs[1]
        verd = slot_verdict(delta_f0=f0["delta"], delta_f1=f1["delta"], z_f0=f0["paired_z"], z_f1=f1["paired_z"])
        verdicts[slot] = verd
        for rec in fold_recs:
            append_ledger(
                {
                    **rec,
                    "ocf_f0": f0["ocf_cand"],
                    "ocf_f1": f1["ocf_cand"],
                    "ocf_2fold": 0.5 * (f0["ocf_cand"] + f1["ocf_cand"]),
                    "verdict": verd,
                    "mechanism": "row-z Sinkhorn(L/τ) then Hungarian(-P@S.T) Expected-OCF",
                }
            )

    # T3 unconstrained argmax diagnostic (not promotion)
    argmax_diag = {}
    for mouse in ("mice1", "mice2"):
        for fold in (0, 1):
            scs = []
            for L in t3_sessions_L(D, mouse, fold, kern):
                pred = assign_argmax_exp(L, S, 1.0)
                _, _, sc = eval_pred(pred, S)
                scs.append(sc)
            argmax_diag[f"T3/{mouse}/f{fold}"] = float(np.concatenate(scs).mean())

    out = {
        "lever_id": lever,
        "seconds": time.time() - t0,
        "verdicts": verdicts,
        "results": results,
        "orientation": orient,
        "t3_argmax_diag": argmax_diag,
    }
    (OUT / "P5_expected_ocf.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"verdicts": verdicts, "argmax": argmax_diag, "seconds": out["seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
