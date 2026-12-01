#!/usr/bin/env python3
"""Cache M0 per-sample OCF vectors + preds for all T2/T3 slots × 2 folds.

Never recomputes baseline arms after this. Writes under
``.cache_tmp/siclink_data_cache/exp28_krr_assign/m0_scores/``.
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
from siclink.exp28_krr_assign.features import build_kernels
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = CACHE / "m0_scores"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    print("[cache] load", flush=True)
    D, GT, CG, _ = load_dataset_blocks()
    kern = build_kernels(GT, CG, lam=1.0)
    S = load_hybrid_S()
    meta = {"slots": [], "seconds": None}
    force = "--force" in sys.argv
    for fold in (0, 1):
        for mouse in ("mice1", "mice2"):
            path2 = OUT / f"T2_{mouse}_f{fold}.npz"
            if path2.exists() and not force:
                z = np.load(path2)
                print(f"[cache] skip T2 {mouse} f{fold} ocf={float(z['ocf_mean']):.3f}", flush=True)
                meta["slots"].append({"slot": f"T2/{mouse}", "fold": fold, "path": str(path2), "ocf": float(z["ocf_mean"]), "skipped": True})
            else:
                print(f"[cache] T2 {mouse} f{fold}", flush=True)
                r2 = cv_t2_slot(D, mouse, fold, kern, S)
                np.savez_compressed(
                    path2,
                    ocf=r2["scores"].astype(np.float64),
                    pred=r2["pred"].astype(np.int64),
                    yt=np.arange(2748, dtype=np.int64),
                    ocf_mean=np.float64(r2["ocf"]),
                    top1=np.float64(r2["top1"]),
                    top20=np.float64(r2.get("top20", np.nan)),
                )
                meta["slots"].append({"slot": f"T2/{mouse}", "fold": fold, "path": str(path2), "ocf": r2["ocf"]})

            path3 = OUT / f"T3_{mouse}_f{fold}.npz"
            if path3.exists() and not force:
                z = np.load(path3)
                print(f"[cache] skip T3 {mouse} f{fold} ocf={float(z['ocf_mean']):.3f}", flush=True)
                meta["slots"].append({"slot": f"T3/{mouse}", "fold": fold, "path": str(path3), "ocf": float(z["ocf_mean"]), "skipped": True})
            else:
                print(f"[cache] T3 {mouse} f{fold}", flush=True)
                r3 = cv_t3_slot(D, mouse, fold, kern, S)
                yt3 = np.tile(np.arange(2748, dtype=np.int64), 4)
                np.savez_compressed(
                    path3,
                    ocf=r3["scores"].astype(np.float64),
                    pred=r3.get("pred", np.array([])).astype(np.int64) if r3.get("pred") is not None else np.array([], dtype=np.int64),
                    ocf_mean=np.float64(r3["ocf"]),
                    top1=np.float64(r3["top1"]),
                    yt=yt3,
                )
                meta["slots"].append({"slot": f"T3/{mouse}", "fold": fold, "path": str(path3), "ocf": r3["ocf"]})
    meta["seconds"] = time.time() - t0
    (OUT / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
