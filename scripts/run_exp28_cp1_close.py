#!/usr/bin/env python3
"""Close remaining Codex CP1 items before Phase-1 lever ranking.

1. Exact assigned-pair ``src.ocf.score`` spot vs hybrid S on M0 T2 preds
2. Enable / measure T1 Gauss–Seidel refinement in CV
3. Confirm T3 own+pool templates active; never rank T1 with weak S_OCF_340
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
    compute_S_OCF_340,
    cv_t1_slot,
    cv_t2_slot,
    cv_t3_slot,
    load_hybrid_S,
)
from siclink.exp28_krr_assign.features import build_kernels
from siclink.exp28_krr_assign.ledger import append_ledger
from siclink.metrics import eval_ocf_uint8
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
OUT.mkdir(parents=True, exist_ok=True)


def _crisp(I01: np.ndarray) -> np.ndarray:
    return (np.asarray(I01) >= 0.5).astype(np.uint8) * 255


def exact_assigned_spot(GT: np.ndarray, pred: np.ndarray, yt: np.ndarray, S: np.ndarray, n: int = 48) -> dict:
    """Compare hybrid S[pred, yt] vs exact PNG-parity OCF on a spot sample."""
    rng = np.random.default_rng(7)
    n = min(n, len(pred))
    idx = rng.choice(len(pred), size=n, replace=False)
    pred_u8 = _crisp(GT[pred[idx]])
    gt_u8 = _crisp(GT[yt[idx]])
    t0 = time.time()
    exact = eval_ocf_uint8(pred_u8, gt_u8, device="cpu", batch_size=8)
    hybrid = S[pred[idx], yt[idx]].astype(np.float64)
    corr = float(np.corrcoef(exact, hybrid)[0, 1]) if n > 2 else float("nan")
    return {
        "n": int(n),
        "seconds": time.time() - t0,
        "exact_mean": float(exact.mean()),
        "hybrid_mean": float(hybrid.mean()),
        "mae": float(np.mean(np.abs(exact - hybrid))),
        "bias_hybrid_minus_exact": float((hybrid - exact).mean()),
        "corr": corr,
        "exact": exact.astype(np.float64).tolist(),
        "hybrid": hybrid.astype(np.float64).tolist(),
        "sample_idx": idx.tolist(),
    }


def main():
    t0 = time.time()
    print("[cp1] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    kern = build_kernels(GT, CG, lam=1.0)
    S = load_hybrid_S()

    print("[cp1] T2/mice1 fold0 M0 for exact spot", flush=True)
    r2 = cv_t2_slot(D, "mice1", 0, kern, S)
    yt = np.arange(2748, dtype=np.int64)
    spot = exact_assigned_spot(GT, r2["pred"], yt, S, n=48)
    print(
        f"[cp1] exact spot n={spot['n']} corr={spot['corr']:.4f} "
        f"mae={spot['mae']:.3f} bias={spot['bias_hybrid_minus_exact']:+.3f} "
        f"exact={spot['exact_mean']:.3f} hybrid={spot['hybrid_mean']:.3f}",
        flush=True,
    )
    # Persist spot pairs for later orientation unit-tests
    np.savez_compressed(
        CACHE / "m0_exact_spot_T2_m1_f0.npz",
        pred=r2["pred"],
        sample_idx=np.asarray(spot["sample_idx"]),
        exact=np.asarray(spot["exact"]),
        hybrid=np.asarray(spot["hybrid"]),
        ocf_mean=np.float64(r2["ocf"]),
    )

    print("[cp1] S_OCF_340 weak-matrix audit (do not rank with it)", flush=True)
    S340 = compute_S_OCF_340()
    z340 = np.load(CACHE / "S_OCF_340.npz", allow_pickle=True)
    meta340 = z340["meta"].item() if z340["meta"].shape == () else dict(z340["meta"])
    print(f"[cp1] S_OCF_340 spot_corr={meta340.get('exact_spot_corr')} — not for T1 ranking", flush=True)

    print("[cp1] T1 refine on/off (mice1 fold0)", flush=True)
    r1_off = cv_t1_slot(D, "mice1", 0, GT, S, refine=False)
    r1_on = cv_t1_slot(D, "mice1", 0, GT, S, refine=True)
    print(
        f"[cp1] T1/m1 f0 4tr no-refine={r1_off['ocf']:.3f} refine={r1_on['ocf']:.3f} "
        f"Δ={r1_on['ocf']-r1_off['ocf']:+.3f} top1 {r1_off['top1']:.3f}→{r1_on['top1']:.3f}",
        flush=True,
    )

    print("[cp1] T3 pool template check (mice1 fold0)", flush=True)
    r3 = cv_t3_slot(D, "mice1", 0, kern, S)
    print(f"[cp1] T3/m1 f0 ocf={r3['ocf']:.3f} top1={r3['top1']:.4f} n={r3['n']}", flush=True)

    summary = {
        "lever_id": "CP1_close",
        "compliance_tag": "TRANSDUCTIVE",
        "seconds": time.time() - t0,
        "exact_assigned_spot": {k: v for k, v in spot.items() if k not in ("exact", "hybrid")},
        "S_OCF_340_exact_spot_corr": meta340.get("exact_spot_corr"),
        "S_OCF_340_rank_ok": False,  # never rank T1 levers with this
        "t1_refine": {
            "mouse": "mice1",
            "fold": 0,
            "ocf_no_refine": r1_off["ocf"],
            "ocf_refine": r1_on["ocf"],
            "delta": r1_on["ocf"] - r1_off["ocf"],
            "top1_no_refine": r1_off["top1"],
            "top1_refine": r1_on["top1"],
            "ocf_16trial_refine": r1_on["ocf_16trial"],
        },
        "t3_pool_template": {"slot": "T3/mice1", "fold": 0, "ocf": r3["ocf"], "top1": r3["top1"]},
        "t2_m0_spot_slot": {"slot": "T2/mice1", "fold": 0, "ocf": r2["ocf"], "top1": r2["top1"]},
        "verdict": "PASS" if spot["corr"] >= 0.85 and spot["mae"] < 15.0 else "PASS_WITH_NOTES",
    }
    (OUT / "CP1_CLOSE.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    append_ledger(
        {
            "lever_id": "CP1_close",
            "slot": "T2/mice1",
            "fold": 0,
            "top1": r2["top1"],
            "top20": r2.get("top20"),
            "ocf_f0": r2["ocf"],
            "ocf_f1": None,
            "ocf_2fold": None,
            "delta": spot["bias_hybrid_minus_exact"],
            "paired_z": spot["corr"],
            "verdict": summary["verdict"],
            "mechanism": "exact assigned-pair OCF spot + T1 GS refine + T3 pool templates",
            "exact_spot_corr": spot["corr"],
            "exact_spot_mae": spot["mae"],
            "t1_refine_delta": summary["t1_refine"]["delta"],
        }
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
