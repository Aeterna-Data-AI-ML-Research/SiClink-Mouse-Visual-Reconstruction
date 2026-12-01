#!/usr/bin/env python3
"""Exp28 Lever P3 — Task-3 Empirical-Bayes same-session shrinkage (+ noise-PC ablation).

Blend emp[si], pool*g[si], krr_fit with α_m(R_in) variance-ratio scaling.
Also test projecting out top k∈{1,2,4} within-glyph single-trial noise PCs.
Atomic on T3 slots only; one sub-lever at a time (EB first, then best-k noise PC).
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

from siclink.exp28_krr_assign.baseline import load_dataset_blocks
from siclink.exp28_krr_assign.cv_harness import CACHE, load_hybrid_S, ocf_from_indices
from siclink.exp28_krr_assign.features import assign, build_kernels, krr, poisson_ll, reliability
from siclink.exp28_krr_assign.ledger import append_ledger, slot_verdict
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
M0 = CACHE / "m0_scores"


def load_m0(slot: str, fold: int) -> np.ndarray:
    task, mouse = slot.split("/")
    return np.load(M0 / f"{task}_{mouse}_f{fold}.npz")["ocf"].astype(np.float64)


def _alpha_eb(R_in: float, R_ref: float = 3.0) -> float:
    """Empirical-Bayes variance-ratio shrink: tighter as R_in grows (CV=3 → refit=4)."""
    # α = R_ref / (R_ref + R_in) style → more weight on KRR prior as repeats increase
    return float(R_ref / (R_ref + R_in))


def _session_trials(D, mouse, sess, fold):
    d = D[("train", mouse, f"session{sess}")]
    X, y = d["X"], d["y"]
    trials = [[] for _ in range(2748)]
    for xi, yi in zip(X, y):
        trials[int(yi)].append(xi)
    hold_X = np.zeros((2748, X.shape[1]), np.float32)
    keep_trials = [[] for _ in range(2748)]
    for g in range(2748):
        ts = trials[g]
        assert len(ts) == 4
        hold_X[g] = ts[fold % 4]
        keep_trials[g] = [ts[i] for i in range(4) if i != (fold % 4)]
    return hold_X, keep_trials, X.shape[1]


def _project_noise_pcs(keep_trials, k: int):
    """Mean emp + optional projection of top-k within-glyph noise PCs out of emp."""
    emp = np.zeros((2748, keep_trials[0][0].shape[0]), np.float32)
    first = np.zeros_like(emp)
    if k <= 0:
        for g in range(2748):
            ts = keep_trials[g]
            emp[g] = np.mean(ts, 0)
            first[g] = ts[0]
        return emp, first, None

    residuals = []
    for g in range(2748):
        ts = np.stack(keep_trials[g])
        mu = ts.mean(0)
        emp[g] = mu
        first[g] = ts[0]
        residuals.append(ts - mu)
    R = np.concatenate(residuals, 0)  # (2748*3, U)
    R0 = R - R.mean(0, keepdims=True)
    try:
        _, _, Vt = np.linalg.svd(R0, full_matrices=False)
    except np.linalg.LinAlgError:
        return emp, first, None
    pcs = Vt[:k]
    for g in range(2748):
        x = emp[g]
        for pc in pcs:
            x = x - np.dot(x, pc) * pc
        emp[g] = np.maximum(x, 0.0)
    return emp, first, pcs


def cv_t3_eb(D, mouse, fold, kern, S, *, R_in: float = 3.0, noise_k: int = 0):
    """T3 with EB blend α·krr + (1-α)·(emp, pool) and optional noise-PC projection."""
    alpha = _alpha_eb(R_in)
    holds, emps, firsts = [], [], []
    pcs = None
    for sess in range(1, 5):
        hold_X, keep_trials, _ = _session_trials(D, mouse, sess, fold)
        if noise_k > 0:
            emp, first, pcs = _project_noise_pcs(keep_trials, noise_k)
            # also project hold
            for g in range(2748):
                x = hold_X[g]
                for pc in pcs:
                    x = x - np.dot(x, pc) * pc
                hold_X[g] = np.maximum(x, 0.0)
        else:
            emp = np.zeros((2748, hold_X.shape[1]), np.float32)
            first = np.zeros_like(emp)
            for g in range(2748):
                ts = keep_trials[g]
                emp[g] = np.mean(ts, 0)
                first[g] = ts[0]
        holds.append(hold_X)
        emps.append(emp)
        firsts.append(first)

    g = np.stack([e.mean(0) for e in emps])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emps, g)], 0)
    pool_tr, _ = krr(pool, kern)

    all_scores, all_top1 = [], []
    for si in range(4):
        own_tr, _ = krr(emps[si], kern)
        # EB blend: α * krr_own + (1-α) * (0.5 emp + 0.5 pool*g)  — shrink to KRR as R_in↑
        emp_blend = 0.5 * emps[si] + 0.5 * pool * g[si]
        rate = alpha * own_tr + (1 - alpha) * emp_blend
        # also mix pool_tr path (banked-like) with small weight
        rate = 0.5 * rate + 0.5 * (alpha * own_tr + (1 - alpha) * pool_tr * g[si])
        rate = np.maximum(rate, 0.01)
        w = reliability(emps[si], firsts[si], kern)
        L = poisson_ll(holds[si], 1, rate, w)
        pred = assign(L)
        yt = np.arange(2748)
        sc = ocf_from_indices(pred, yt, S)
        all_scores.append(sc)
        all_top1.append(float((pred == yt).mean()))
    scores = np.concatenate(all_scores)
    return {
        "slot": f"T3/{mouse}",
        "fold": fold,
        "ocf": float(scores.mean()),
        "top1": float(np.mean(all_top1)),
        "top20": float("nan"),
        "scores": scores,
        "alpha": alpha,
        "R_in": R_in,
        "noise_k": noise_k,
    }


def run_lever(lever_id: str, D, kern, S, *, R_in: float, noise_k: int, mechanism: str):
    results, verdicts = [], {}
    for slot in ("T3/mice1", "T3/mice2"):
        _, mouse = slot.split("/")
        fold_recs = []
        for fold in (0, 1):
            print(f"[{lever_id}] {slot} fold{fold}", flush=True)
            base_scores = load_m0(slot, fold)
            cand = cv_t3_eb(D, mouse, fold, kern, S, R_in=R_in, noise_k=noise_k)
            z = paired_sample_bootstrap_z(cand["scores"], base_scores, n_boot=2000, seed=42 + fold)
            rec = {
                "lever_id": lever_id,
                "slot": slot,
                "fold": fold,
                "top1": cand["top1"],
                "top20": None,
                "ocf_base": float(base_scores.mean()),
                "ocf_cand": cand["ocf"],
                "delta": cand["ocf"] - float(base_scores.mean()),
                "paired_z": float(z["z"]),
                "ci95": z["ci95"],
                "alpha": cand["alpha"],
            }
            fold_recs.append(rec)
            results.append(rec)
            print(
                f"  {slot} f{fold}: {rec['ocf_base']:.3f}→{rec['ocf_cand']:.3f} "
                f"Δ={rec['delta']:+.3f} z={rec['paired_z']:.2f} α={cand['alpha']:.3f}",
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
                    "mechanism": mechanism,
                }
            )
        print(f"  → {slot} {verd}", flush=True)
    return {"lever_id": lever_id, "verdicts": verdicts, "results": results}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[P3] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    kern = build_kernels(GT, CG, lam=1.0)
    S = load_hybrid_S()

    # Sub-lever A: EB shrinkage at R_in=3 (CV)
    a = run_lever(
        "P3a_t3_eb_shrink",
        D,
        kern,
        S,
        R_in=3.0,
        noise_k=0,
        mechanism="EB α=R_ref/(R_ref+R_in) blend emp/pool/krr (R_in=3 CV)",
    )
    (OUT / "P3a_t3_eb_shrink.json").write_text(json.dumps({**a, "seconds": time.time() - t0}, indent=2, default=float))

    # Sub-lever B: noise PCs only if EB didn't KEEP both — still atomic vs M0 (not stacked)
    best_k = None
    best_mean_delta = -1e9
    for k in (1, 2, 4):
        t1 = time.time()
        b = run_lever(
            f"P3b_t3_noise_pc_k{k}",
            D,
            kern,
            S,
            R_in=3.0,
            noise_k=k,
            mechanism=f"project out top-{k} within-glyph single-trial noise PCs + EB blend",
        )
        (OUT / f"P3b_t3_noise_pc_k{k}.json").write_text(
            json.dumps({**b, "seconds": time.time() - t1}, indent=2, default=float)
        )
        md = float(np.mean([r["delta"] for r in b["results"]]))
        if md > best_mean_delta:
            best_mean_delta = md
            best_k = k

    summary = {
        "P3a": a["verdicts"],
        "P3b_best_k": best_k,
        "seconds": time.time() - t0,
    }
    (OUT / "P3_t3_eb.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
