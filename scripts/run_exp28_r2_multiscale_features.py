#!/usr/bin/env python3
"""Exp28 Phase-1 R2: OCF-aligned multi-scale visual features (atomic).

Adds σ=4 second-deriv energy, Sobel first-deriv energy (4 angles), and 8×8 ink.
Keeps RBF KRR + Poisson + Hungarian unchanged. Windows = baseline.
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
from scipy.ndimage import gaussian_filter

from siclink.exp28_krr_assign.baseline import load_dataset_blocks
from siclink.exp28_krr_assign.cv_harness import cv_t2_slot, cv_t3_slot, load_hybrid_S
from siclink.exp28_krr_assign.features import (
    LAM_DEFAULT,
    assign,
    glyph_features,
    krr,
    poisson_ll,
    reliability,
    sqdist,
)
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
LEDGER = OUT / "EXPERIMENT_LEDGER.jsonl"


def glyph_features_r2(I: np.ndarray) -> np.ndarray:
    fs = [glyph_features(I)]  # baseline block
    # extra σ=4 second-deriv
    s = 4
    gxx = gaussian_filter(I, (0, s, s), order=(0, 0, 2))
    gyy = gaussian_filter(I, (0, s, s), order=(0, 2, 0))
    gxy = gaussian_filter(I, (0, s, s), order=(0, 1, 1))
    for th in np.arange(4) * np.pi / 4:
        d = np.cos(th) ** 2 * gxx + np.sin(th) ** 2 * gyy + 2 * np.sin(th) * np.cos(th) * gxy
        fs.append(gaussian_filter(d**2, (0, 3, 3))[:, 4::8, 4::8].reshape(len(I), -1))
    # first-deriv (Sobel-like via gaussian order=1) energy
    for s in (1, 2):
        gx = gaussian_filter(I, (0, s, s), order=(0, 0, 1))
        gy = gaussian_filter(I, (0, s, s), order=(0, 1, 0))
        for th in np.arange(4) * np.pi / 4:
            d = np.cos(th) * gx + np.sin(th) * gy
            fs.append(gaussian_filter(d**2, (0, 2, 2))[:, 4::8, 4::8].reshape(len(I), -1))
    # 8×8 ink density
    fs.append(gaussian_filter(I, (0, 1, 1))[:, 4::8, 4::8].reshape(len(I), -1))
    return np.concatenate(fs, 1)


def build_kernels_from_feat(Ftr, Fc, lam=LAM_DEFAULT):
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr, Fc = (Ftr - mu) / sd, (Fc - mu) / sd
    D2 = sqdist(Ftr, Ftr)
    gamma = 1 / (4 * np.median(D2))
    K_tt = np.exp(-gamma * D2)
    K_ct = np.exp(-gamma * sqdist(Fc, Ftr))
    K_inv = np.linalg.inv(K_tt + lam * np.eye(len(K_tt)))
    half = np.random.default_rng(1).permutation(len(Ftr))
    return {
        "K_tt": K_tt,
        "K_ct": K_ct,
        "K_inv": K_inv,
        "lam": lam,
        "HA": half[: len(Ftr) // 2],
        "HB": half[len(Ftr) // 2 :],
    }


def eval_arm(feat_fn, name):
    D, GT, CG, _ = load_dataset_blocks()
    Ftr, Fc = feat_fn(GT), feat_fn(CG)
    kern = build_kernels_from_feat(Ftr, Fc)
    S = load_hybrid_S()
    rows = []
    for fold in (0, 1):
        for mouse in ("mice1", "mice2"):
            r2 = cv_t2_slot(D, mouse, fold, kern, S)
            r3 = cv_t3_slot(D, mouse, fold, kern, S)
            rows.append({"task": "T2", **{k: v for k, v in r2.items()}})
            rows.append({"task": "T3", **{k: v for k, v in r3.items()}})
    return {"name": name, "rows": rows}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("[R2] baseline features", flush=True)
    t0 = time.time()
    base = eval_arm(glyph_features, "baseline")
    print(f"[R2] baseline done {time.time()-t0:.0f}s", flush=True)
    print("[R2] multiscale features", flush=True)
    t0 = time.time()
    cand = eval_arm(glyph_features_r2, "R2_multiscale")
    print(f"[R2] cand done {time.time()-t0:.0f}s", flush=True)

    Ib = {(r["slot"], r["fold"], r["task"]): r for r in base["rows"]}
    Ic = {(r["slot"], r["fold"], r["task"]): r for r in cand["rows"]}
    results = []
    verdicts = {}
    for slot in ("T2/mice1", "T2/mice2", "T3/mice1", "T3/mice2"):
        task = slot[:2]
        zs = []
        deltas = []
        for fold in (0, 1):
            b, c = Ib[(slot, fold, task)], Ic[(slot, fold, task)]
            z = paired_sample_bootstrap_z(c["scores"], b["scores"], n_boot=500, seed=42 + fold)
            rec = {
                "lever_id": "R2_multiscale_features",
                "slot": slot,
                "fold": fold,
                "ocf_base": b["ocf"],
                "ocf_cand": c["ocf"],
                "delta": c["ocf"] - b["ocf"],
                "top1_base": b.get("top1"),
                "top1_cand": c.get("top1"),
                "top20_base": b.get("top20"),
                "top20_cand": c.get("top20"),
                "paired_z": float(z["z"]),
            }
            results.append(rec)
            zs.append(rec["paired_z"])
            deltas.append(rec["delta"])
            print(f"{slot} f{fold}: {b['ocf']:.3f}→{c['ocf']:.3f} Δ={rec['delta']:+.3f} z={rec['paired_z']:.2f}", flush=True)
        keep = all(d > 0 for d in deltas) and min(zs) >= 2.5
        verdicts[slot] = "KEEP" if keep else "KILL"
        for rec in results:
            if rec["slot"] != slot:
                continue
            f0 = next(r for r in results if r["slot"] == slot and r["fold"] == 0)
            f1 = next(r for r in results if r["slot"] == slot and r["fold"] == 1)
            entry = {
                **rec,
                "ocf_f0": f0["ocf_cand"],
                "ocf_f1": f1["ocf_cand"],
                "ocf_2fold": 0.5 * (f0["ocf_cand"] + f1["ocf_cand"]),
                "verdict": verdicts[slot],
                "mechanism": "add σ=4 2nd-deriv + Sobel 1st-deriv + 8x8 ink to glyph features",
            }
            with LEDGER.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

    out = {"lever_id": "R2_multiscale_features", "verdicts": verdicts, "results": results}
    (OUT / "R2_multiscale_features.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"verdicts": verdicts}, indent=2))


if __name__ == "__main__":
    main()
