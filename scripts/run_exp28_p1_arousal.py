#!/usr/bin/env python3
"""Exp28 Lever P1 — per-trial multiplicative arousal gain (T2 & T3 only).

Atomic vs current M0 champion (cached hybrid assigned-pair OCF).
Promote per slot iff both folds Δ>0 and paired_z≥2.5.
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
from siclink.exp28_krr_assign.cv_harness import CACHE, cv_t2_slot, cv_t3_slot, load_hybrid_S
from siclink.exp28_krr_assign.features import build_kernels, poisson_ll, poisson_ll_arousal
from siclink.exp28_krr_assign.ledger import append_ledger, slot_verdict
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
M0 = CACHE / "m0_scores"
LEVER = "P1_arousal_gain"


def load_m0(slot: str, fold: int) -> np.ndarray:
    task, mouse = slot.split("/")
    path = M0 / f"{task}_{mouse}_f{fold}.npz"
    if not path.exists():
        raise FileNotFoundError(f"M0 cache missing: {path} — run run_exp28_cache_m0_scores.py first")
    return np.load(path)["ocf"].astype(np.float64)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[P1] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    kern = build_kernels(GT, CG, lam=1.0)
    S = load_hybrid_S()

    results = []
    verdicts = {}
    for slot in ("T2/mice1", "T2/mice2", "T3/mice1", "T3/mice2"):
        task, mouse = slot.split("/")
        fold_recs = []
        for fold in (0, 1):
            print(f"[P1] {slot} fold{fold}", flush=True)
            base_scores = load_m0(slot, fold)
            if task == "T2":
                base = cv_t2_slot(D, mouse, fold, kern, S, ll_fn=poisson_ll)
                cand = cv_t2_slot(D, mouse, fold, kern, S, ll_fn=poisson_ll_arousal)
            else:
                base = cv_t3_slot(D, mouse, fold, kern, S, ll_fn=poisson_ll)
                cand = cv_t3_slot(D, mouse, fold, kern, S, ll_fn=poisson_ll_arousal)
            # Prefer cached M0 vectors when they match recomputed base mean (parity)
            if abs(float(base_scores.mean()) - base["ocf"]) > 0.05:
                print(
                    f"[P1] WARN {slot} f{fold}: cache mean={base_scores.mean():.3f} "
                    f"recomp={base['ocf']:.3f} — using recomp base scores",
                    flush=True,
                )
                base_scores = base["scores"].astype(np.float64)
            z = paired_sample_bootstrap_z(cand["scores"], base_scores, n_boot=2000, seed=42 + fold)
            rec = {
                "lever_id": LEVER,
                "slot": slot,
                "fold": fold,
                "top1": cand["top1"],
                "top20": cand.get("top20"),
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
        verd = slot_verdict(
            delta_f0=f0["delta"],
            delta_f1=f1["delta"],
            z_f0=f0["paired_z"],
            z_f1=f1["paired_z"],
        )
        verdicts[slot] = verd
        for rec in fold_recs:
            entry = {
                **rec,
                "ocf_f0": f0["ocf_cand"],
                "ocf_f1": f1["ocf_cand"],
                "ocf_2fold": 0.5 * (f0["ocf_cand"] + f1["ocf_cand"]),
                "verdict": verd,
                "mechanism": "per-trial arousal ĝ=Σw c / Σw μ clipped [0.5,2] in Poisson LL",
            }
            append_ledger(entry)
        print(f"  → {slot} {verd}", flush=True)

    out = {
        "lever_id": LEVER,
        "seconds": time.time() - t0,
        "verdicts": verdicts,
        "results": results,
    }
    (OUT / "P1_arousal_gain.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"verdicts": verdicts, "seconds": out["seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
