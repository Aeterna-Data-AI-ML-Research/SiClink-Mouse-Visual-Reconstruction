#!/usr/bin/env python3
"""Exp28 Stage-2 Lever V2 — multi-kernel KRR K_total=(1-α)K_m0 + α K_vision.

Only runs if V1 Fold-0 gate cleared (`V1_vision_krr.json`).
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
from siclink.exp28_krr_assign.cv_harness import CACHE, load_hybrid_S
from siclink.exp28_krr_assign.features import LAM_DEFAULT, assign, build_kernels, glyph_features, sqdist
from siclink.exp28_krr_assign.ledger import append_ledger, slot_verdict
from siclink.exp28_krr_assign.vision_features import extract_convnext_raw, pca_fit_transform, build_vision_kernels
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
M0 = CACHE / "m0_scores"
ALPHA_GRID = (0.0, 0.15, 0.30, 0.50)
LEVER = "V2_multikernel_krr"


def main():
    v1 = OUT / "V1_vision_krr.json"
    if not v1.exists() or not json.loads(v1.read_text()).get("fold0_gate"):
        print("[V2] SKIP — V1 Fold-0 gate not cleared", flush=True)
        (OUT / "V2_multikernel.json").write_text(json.dumps({"skipped": True, "reason": "V1_F0_gate"}))
        return

    # Import eval helpers from V1
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_exp28_v1_vision_krr as v1mod

    t0 = time.time()
    meta = json.loads(v1.read_text())
    D_pca, c = meta["best_D"], meta["best_c"]
    print(f"[V2] load; using V1 best D={D_pca} c={c}", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    S = load_hybrid_S()
    F_gt = extract_convnext_raw(GT, tag="GT2748")
    F_cg = extract_convnext_raw(CG, tag="CG340")
    F_pca, st = pca_fit_transform(F_gt, np.arange(2748), n_components=D_pca)
    F_cg_pca = (F_cg.astype(np.float64) - st["mu"]) @ st["W"]
    F_cg_pca /= np.linalg.norm(F_cg_pca, axis=1, keepdims=True) + 1e-8

    # K_m0 from ink features (unit diagonal RBF)
    Ftr, Fc = glyph_features(GT), glyph_features(CG)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    Ftr, Fc = (Ftr - mu) / sd, (Fc - mu) / sd
    D2 = sqdist(Ftr, Ftr)
    med = float(np.median(np.sqrt(np.maximum(D2[np.triu_indices(len(Ftr), 1)], 0))))
    sigma_m0 = max(med, 1e-6)
    K_m0 = np.exp(-D2 / (2 * sigma_m0**2))
    K_m0_ct = np.exp(-sqdist(Fc, Ftr) / (2 * sigma_m0**2))
    assert np.max(np.abs(np.diag(K_m0) - 1)) < 1e-5

    Kv = build_vision_kernels(F_pca, F_cg_pca, c=c, lam=LAM_DEFAULT)
    K_vis, K_vis_ct = Kv["K_tt"], Kv["K_ct"]
    # match off-diag scale: already both RBF unit diag
    print(
        f"[V2] K_m0 off_std={K_m0[np.triu_indices(len(K_m0),1)].std():.4f} "
        f"K_vis off_std={Kv['off_std']:.4f}",
        flush=True,
    )

    half = np.random.default_rng(1).permutation(2748)

    def make_kern(alpha):
        Kt = (1 - alpha) * K_m0 + alpha * K_vis
        Kct = (1 - alpha) * K_m0_ct + alpha * K_vis_ct
        # renormalize diag to 1
        d = np.sqrt(np.maximum(np.diag(Kt), 1e-12))
        Kt = Kt / (d[:, None] * d[None, :])
        Kct = Kct / (d[None, :] * np.ones((len(Kct), 1)))  # rough
        # better: candidates against train — scale by train diag only
        Kct = ((1 - alpha) * K_m0_ct + alpha * K_vis_ct) / d[None, :]
        # row-normalize cand? keep simple blend without re-norm of Kct beyond train scale
        Kct = (1 - alpha) * K_m0_ct + alpha * K_vis_ct
        np.fill_diagonal(Kt, 1.0)
        K_inv = np.linalg.inv(Kt + LAM_DEFAULT * np.eye(len(Kt)))
        return {
            "K_tt": Kt,
            "K_ct": Kct,
            "K_inv": K_inv,
            "lam": LAM_DEFAULT,
            "HA": half[:1374],
            "HB": half[1374:],
        }

    kern_m0 = build_kernels(GT, CG, lam=1.0)
    verdicts, results = {}, []
    for mouse in ("mice1", "mice2"):
        # tune alpha on fold0 T2 inner OOF (session hold)
        best_a, best_ocf = 0.0, -1.0
        for a in ALPHA_GRID:
            kern = make_kern(a)
            # score T2 fold0
            r = v1mod.eval_t2(D, mouse, 0, kern, kern, S, 0.0)  # pure multi-K as both
            # Actually L from multi-K only: pass kern as both m0 and vis with w=0 uses L0=multi
            r = v1mod.eval_t2(D, mouse, 0, kern, kern_m0, S, 0.0)
            if r["ocf"] > best_ocf:
                best_ocf, best_a = r["ocf"], a
        print(f"[V2] {mouse} α*={best_a} (T2 F0 OOF≈{best_ocf:.3f})", flush=True)
        kern = make_kern(best_a)
        for task in ("T2", "T3"):
            slot = f"{task}/{mouse}"
            fold_recs = []
            for fold in (0, 1):
                if task == "T2":
                    cand = v1mod.eval_t2(D, mouse, fold, kern, kern_m0, S, 0.0)
                else:
                    cand = v1mod.eval_t3(D, mouse, fold, kern, kern_m0, S, 0.0)
                base = np.load(M0 / f"{task}_{mouse}_f{fold}.npz")["ocf"].astype(np.float64)
                z = paired_sample_bootstrap_z(cand["scores"], base, n_boot=2000, seed=42 + fold)
                rec = {
                    "lever_id": LEVER,
                    "slot": slot,
                    "fold": fold,
                    "top1": cand["top1"],
                    "top20": cand.get("top20"),
                    "ocf_base": float(base.mean()),
                    "ocf_cand": cand["ocf"],
                    "delta": cand["ocf"] - float(base.mean()),
                    "paired_z": float(z["z"]),
                    "alpha": best_a,
                }
                fold_recs.append(rec)
                results.append(rec)
                print(
                    f"[V2] {slot} f{fold}: {rec['ocf_base']:.3f}→{rec['ocf_cand']:.3f} "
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
                        "mechanism": f"K_total=(1-α)K_m0+α K_vision α={best_a} D={D_pca} c={c}",
                    }
                )
    out = {"lever_id": LEVER, "verdicts": verdicts, "results": results, "seconds": time.time() - t0}
    (OUT / "V2_multikernel.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({"verdicts": verdicts}, indent=2), flush=True)


if __name__ == "__main__":
    main()
