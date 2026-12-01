#!/usr/bin/env python3
"""Exp28 Lever P2 — diagnose T2/m1 fold swing + SNR-block / damped EM adaptation.

Atomic on T2 slots only. BLOCKED: global CORAL / Procrustes.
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
from siclink.exp28_krr_assign.cv_harness import (
    CACHE,
    FOLD_HOLD,
    _emp_first,
    cv_t2_slot,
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
LEVER = "P2_t2_snr_em"


def load_m0(slot: str, fold: int) -> np.ndarray:
    task, mouse = slot.split("/")
    return np.load(M0 / f"{task}_{mouse}_f{fold}.npz")["ocf"].astype(np.float64)


def diagnose_mice1_fold1(D: dict, kern: dict) -> dict:
    """Log top drifted / quiet units in mice1 session3 (Fold-1 hold)."""
    mouse = "mice1"
    hold = FOLD_HOLD[1]  # session3
    fit_sess = [s for s in range(1, 5) if s != hold]
    tr = [D[("train", mouse, f"session{s}")] for s in fit_sess]
    emp, first = _emp_first(tr)
    empm = np.mean(emp, 0)
    hold_d = D[("train", mouse, f"session{hold}")]
    cnt = np.zeros((2748, hold_d["X"].shape[1]), np.float32)
    np.add.at(cnt, hold_d["y"], hold_d["X"])
    rate_h = cnt / 4.0
    # per-unit mean rate drift + quietness
    mu_fit = empm.mean(0)
    mu_hold = rate_h.mean(0)
    drift = mu_hold - mu_fit
    quiet = mu_hold / (mu_fit + 1e-3)
    U = drift.shape[0]
    top_drift = np.argsort(np.abs(drift))[-20:][::-1]
    top_quiet = np.argsort(quiet)[:20]
    return {
        "hold_session": hold,
        "n_units": int(U),
        "drift_mean_abs": float(np.mean(np.abs(drift))),
        "top_drift_units": [
            {"unit": int(u), "drift": float(drift[u]), "fit": float(mu_fit[u]), "hold": float(mu_hold[u])}
            for u in top_drift
        ],
        "top_quiet_units": [
            {"unit": int(u), "ratio": float(quiet[u]), "fit": float(mu_fit[u]), "hold": float(mu_hold[u])}
            for u in top_quiet
        ],
    }


def _split_half_snr_weights(cnt: np.ndarray, y: np.ndarray, X: np.ndarray, U_feat: int) -> np.ndarray:
    """Unsupervised 4-trial split-half SNR → √SNR block weights per unit-feature.

    Rebuilds 4 trials/glyph from raw X, splits 2/2, correlates across glyphs.
    """
    trials = [[] for _ in range(2748)]
    for xi, yi in zip(X, y):
        trials[int(yi)].append(xi)
    A = np.zeros((2748, U_feat), np.float32)
    B = np.zeros_like(A)
    for g in range(2748):
        ts = trials[g]
        assert len(ts) == 4
        A[g] = 0.5 * (ts[0] + ts[1])
        B[g] = 0.5 * (ts[2] + ts[3])
    snr = np.zeros(U_feat, np.float64)
    for j in range(U_feat):
        a, b = A[:, j], B[:, j]
        if a.std() < 1e-8 or b.std() < 1e-8:
            snr[j] = 0.0
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        snr[j] = max(r, 0.0) / max(1.0 - max(r, 0.0), 1e-3)
    w = np.sqrt(snr + 1e-6)
    return (w / max(w.mean(), 1e-6)).astype(np.float64)


def cv_t2_snr_em(D, mouse, fold, kern, S, *, n_em: int = 3, damp: float = 0.5, w_emp: float = 0.25):
    """T2 with split-half √SNR unit weights + damped EM gain/offset on high-conf pairs."""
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
    # √SNR block weights (unsupervised on held-out session's 4 trials)
    w_snr = _split_half_snr_weights(cnt, d["y"], d["X"], d["X"].shape[1])
    w = w2 * w_snr
    w = w / max(w.mean(), 1e-6)

    gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    rate = base * gain
    L = poisson_ll(cnt, 4, rate, w)
    pred = assign(L)

    # Damped EM: per-unit gain/offset on high-confidence assigned pairs
    for _ in range(n_em):
        # high-conf: top 25% margin (best − 2nd best LL)
        top2 = np.partition(L, -2, axis=1)[:, -2:]
        margin = top2[:, 1] - top2[:, 0]
        thr = np.quantile(margin, 0.75)
        mask = margin >= thr
        if mask.sum() < 50:
            break
        obs = cnt[mask] / 4.0
        tmpl = rate[pred[mask]]
        # per-unit gain/offset: obs ≈ g * tmpl + b
        g_u = np.ones(rate.shape[1], np.float64)
        b_u = np.zeros(rate.shape[1], np.float64)
        for j in range(rate.shape[1]):
            x, y = tmpl[:, j], obs[:, j]
            if x.std() < 1e-8:
                continue
            # least squares y = g x + b
            Xd = np.stack([x, np.ones_like(x)], 1)
            coef, _, _, _ = np.linalg.lstsq(Xd, y, rcond=None)
            g_u[j], b_u[j] = coef
        g_u = np.clip(g_u, 0.5, 2.0)
        b_u = np.clip(b_u, -0.5, 0.5)
        # damp toward identity
        g_u = 1.0 + damp * (g_u - 1.0)
        b_u = damp * b_u
        rate = np.maximum(rate * g_u[None] + b_u[None], 0.01)
        L = poisson_ll(cnt, 4, rate, w)
        pred = assign(L)

    yt = np.arange(2748, dtype=np.int64)
    scores = ocf_from_indices(pred, yt, S)
    ranks = (-L).argsort(1)
    r20 = float(np.mean([yt[i] in ranks[i, :20] for i in range(2748)]))
    return {
        "slot": f"T2/{mouse}",
        "fold": fold,
        "ocf": float(scores.mean()),
        "top1": float((pred == yt).mean()),
        "top20": r20,
        "scores": scores,
        "pred": pred,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[P2] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    kern = build_kernels(GT, CG, lam=1.0)
    S = load_hybrid_S()

    diag = diagnose_mice1_fold1(D, kern)
    (OUT / "P2_mice1_session3_unit_drift.json").write_text(json.dumps(diag, indent=2))
    print(
        f"[P2] mice1 s{diag['hold_session']} drift_mean_abs={diag['drift_mean_abs']:.4f} "
        f"top_quiet[0]={diag['top_quiet_units'][0]}",
        flush=True,
    )

    results, verdicts = [], {}
    for slot in ("T2/mice1", "T2/mice2"):
        _, mouse = slot.split("/")
        fold_recs = []
        for fold in (0, 1):
            print(f"[P2] {slot} fold{fold}", flush=True)
            base_scores = load_m0(slot, fold)
            # sanity recompute optional; prefer cache
            cand = cv_t2_snr_em(D, mouse, fold, kern, S)
            z = paired_sample_bootstrap_z(cand["scores"], base_scores, n_boot=2000, seed=42 + fold)
            rec = {
                "lever_id": LEVER,
                "slot": slot,
                "fold": fold,
                "top1": cand["top1"],
                "top20": cand["top20"],
                "ocf_base": float(base_scores.mean()),
                "ocf_cand": cand["ocf"],
                "delta": cand["ocf"] - float(base_scores.mean()),
                "paired_z": float(z["z"]),
                "ci95": z["ci95"],
            }
            fold_recs.append(rec)
            results.append(rec)
            print(
                f"  {slot} f{fold}: {rec['ocf_base']:.3f}→{rec['ocf_cand']:.3f} "
                f"Δ={rec['delta']:+.3f} z={rec['paired_z']:.2f}",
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
                    "mechanism": "4-trial split-half √SNR weights + 3× damped EM unit gain/offset (no CORAL)",
                }
            )
        print(f"  → {slot} {verd}", flush=True)

    out = {"lever_id": LEVER, "seconds": time.time() - t0, "verdicts": verdicts, "results": results, "diag": diag}
    (OUT / "P2_t2_snr_em.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"verdicts": verdicts, "seconds": out["seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
