#!/usr/bin/env python3
"""Exp28 Stage-2 Lever V3 — per-mouse inner-OOF LAM/power/W_EMP + 16-trial T1 diagnostic.

Runs after V1 (always useful as calibration; does not require V1 KEEP).
Does not re-test killed Stage-1 levers.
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
    cv_t1_slot,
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
LAM_GRID = (0.3, 1.0, 3.0)
POW_GRID = (0.5, 0.75, 1.0, 1.25)
WEMP_GRID = (0.0, 0.25, 0.5)
LEVER = "V3_per_mouse_oof_calib"


def t2_ocf(D, mouse, hold_sess, fit_list, kern, S, w_emp, power):
    tr = [D[("train", mouse, f"session{s}")] for s in fit_list]
    emp, first = _emp_first(tr)
    empm = np.mean(emp, 0)
    pm, _ = krr(empm, kern)
    w2 = reliability(empm, np.mean(first, 0), kern, power=power)
    base = (1 - w_emp) * pm + w_emp * empm
    d = D[("train", mouse, f"session{hold_sess}")]
    cnt = np.zeros((2748, d["X"].shape[1]), np.float32)
    np.add.at(cnt, d["y"], d["X"])
    gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    L = poisson_ll(cnt, 4, base * gain, w2)
    pred = assign(L)
    yt = np.arange(2748)
    sc = ocf_from_indices(pred, yt, S)
    return float(sc.mean()), sc, pred


def main():
    t0 = time.time()
    print("[V3] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    S = load_hybrid_S()

    tuned = {}
    for mouse in ("mice1", "mice2"):
        # Inner OOF on Fold-0 geometry: hold s4 true-val unused; among s1,s2,s3 hold s3 for tune
        fit_outer = [1, 2]
        inner_hold = 3
        best, best_cfg = -1.0, {"lam": 1.0, "power": 0.75, "w_emp": 0.25}
        for lam in LAM_GRID:
            kern = build_kernels(GT, CG, lam=lam)
            for power in POW_GRID:
                for w_emp in WEMP_GRID:
                    ocf, _, _ = t2_ocf(D, mouse, inner_hold, fit_outer, kern, S, w_emp, power)
                    if ocf > best:
                        best = ocf
                        best_cfg = {"lam": lam, "power": power, "w_emp": w_emp, "inner_ocf": ocf}
        tuned[mouse] = best_cfg
        print(f"[V3] {mouse} tuned {best_cfg}", flush=True)

    # Confirm 2-fold on T2 (+ T3 with same lam/power; w_emp only T2)
    results, verdicts = [], {}
    for mouse in ("mice1", "mice2"):
        cfg = tuned[mouse]
        kern = build_kernels(GT, CG, lam=cfg["lam"])
        for task in ("T2", "T3"):
            slot = f"{task}/{mouse}"
            fold_recs = []
            for fold in (0, 1):
                if task == "T2":
                    hold = FOLD_HOLD[fold]
                    fit = [s for s in range(1, 5) if s != hold]
                    ocf, sc, pred = t2_ocf(D, mouse, hold, fit, kern, S, cfg["w_emp"], cfg["power"])
                    top1 = float((pred == np.arange(2748)).mean())
                else:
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
                    scs, preds = [], []
                    for si in range(4):
                        own_tr, _ = krr(emps[si], kern)
                        rate = 0.5 * own_tr + 0.5 * pool_tr * g[si]
                        w = reliability(emps[si], firsts[si], kern, power=cfg["power"])
                        L = poisson_ll(holds[si], 1, rate, w)
                        pred = assign(L)
                        scs.append(ocf_from_indices(pred, np.arange(2748), S))
                        preds.append(pred)
                    sc = np.concatenate(scs)
                    ocf = float(sc.mean())
                    top1 = float(np.mean([(p == np.arange(2748)).mean() for p in preds]))

                base = np.load(M0 / f"{task}_{mouse}_f{fold}.npz")["ocf"].astype(np.float64)
                z = paired_sample_bootstrap_z(sc, base, n_boot=2000, seed=42 + fold)
                rec = {
                    "lever_id": LEVER,
                    "slot": slot,
                    "fold": fold,
                    "top1": top1,
                    "top20": None,
                    "ocf_base": float(base.mean()),
                    "ocf_cand": ocf,
                    "delta": ocf - float(base.mean()),
                    "paired_z": float(z["z"]),
                    **{f"cfg_{k}": v for k, v in cfg.items() if k != "inner_ocf"},
                }
                fold_recs.append(rec)
                results.append(rec)
                print(
                    f"[V3] {slot} f{fold}: {rec['ocf_base']:.3f}→{rec['ocf_cand']:.3f} "
                    f"Δ={rec['delta']:+.3f} z={rec['paired_z']:.2f}",
                    flush=True,
                )
            f0, f1 = fold_recs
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
                        "mechanism": f"per-mouse OOF lam={cfg['lam']} power={cfg['power']} w_emp={cfg['w_emp']}",
                    }
                )

    # 16-trial T1 diagnostic (read-only)
    t1_diag = {}
    for mouse in ("mice1", "mice2"):
        for fold in (0, 1):
            r = cv_t1_slot(D, mouse, fold, GT, S, refine=True)
            t1_diag[f"{mouse}/f{fold}"] = {
                "ocf_4trial_refine": r["ocf_4trial"],
                "ocf_16trial": r["ocf_16trial"],
                "top1_4": r["top1_4trial"],
                "top1_16": r["top1_16trial"],
                "snr_gap": r["snr_gap"],
            }
            print(
                f"[V3 T1-diag] {mouse} f{fold}: 4tr={r['ocf_4trial']:.3f} 16tr={r['ocf_16trial']:.3f} "
                f"gap={r['snr_gap']:.3f}",
                flush=True,
            )

    out = {
        "lever_id": LEVER,
        "tuned": tuned,
        "verdicts": verdicts,
        "results": results,
        "t1_16trial_diagnostic": t1_diag,
        "seconds": time.time() - t0,
    }
    (OUT / "V3_oof_calib.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"verdicts": verdicts, "tuned": tuned}, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
