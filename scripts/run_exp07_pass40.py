#!/usr/bin/env python3
"""exp07_pass40 orchestration — hybrid OCF + engines + dual-track packages.

Runs on CUDA worker. Stages under runs/exp07_pass40/. Never touches champion_latest.
ALLOW_KAGGLE_SUBMIT=False forever.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources" / "participant_package_en"))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, ensure_volume_tmpdir, resolve_official_root

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp07_pass40"


def main() -> int:
    ensure_volume_tmpdir()
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("hybrid", "cv", "refit", "all"), default="all")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs-t20", type=int, default=150)
    ap.add_argument("--falsify-only", action="store_true")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "LAUNCH.json").write_text(
        json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "phase": args.phase, "allow_kaggle_submit": False}, indent=2),
        encoding="utf-8",
    )

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    print(f"data root={root}", flush=True)

    if args.phase in ("hybrid", "all"):
        from siclink.features import load_pictures
        from siclink.exp07.hybrid_ocf import build_hybrid_matrix

        pics = load_pictures(root)
        print(f"building hybrid OCF matrix G={len(pics)} on {args.device}", flush=True)
        meta = build_hybrid_matrix(pics, out_path=ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz", device=args.device)
        (OUT / "hybrid_ocf.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("hybrid done", meta, flush=True)

    if args.phase in ("cv", "all"):
        # Falsification-first SpikeDenoiser gate + closed-set fusion CV
        from scripts._exp07_cv import run_two_fold_exp07

        summary = run_two_fold_exp07(root, OUT, device=args.device, epochs_t20=min(60, args.epochs_t20), falsify_only=args.falsify_only)
        (OUT / "cv_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        print("cv summary", json.dumps({k: summary.get(k) for k in ("equal_mean_inductive", "equal_mean_transductive", "falsify")}, indent=2), flush=True)

    if args.phase in ("refit", "all") and not args.falsify_only:
        from scripts._exp07_refit import full_refit_and_predict

        full_refit_and_predict(root, OUT, device=args.device, epochs_t20=args.epochs_t20)

    print("DONE exp07_pass40", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
