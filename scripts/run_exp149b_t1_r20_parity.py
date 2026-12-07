#!/usr/bin/env python3
"""EXP149b — T1 R20 parity trace.

Goal: reproduce the packaged reference `public_R20_choices.npz::Arm_B_iso` with the
ORIGINAL split_half_step0 code path (exp84_v4 bag + rel_v4_power05 + stage1 alphas).
exp99's NumPy path used the refit2748 bag and rel_2748 and mismatched 151/2720 rows.

Zero mismatches here => the reference is reproducible; the next step is the locked
shrinkage test. Any mismatch => the reference depends on an artifact we do not have.

ALLOW_KAGGLE_SUBMIT=False. Read-only on sources/ and runs/ references.
Artifacts -> runs/exp149b_t1_r20_parity/REPORT.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np
import torch

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths
from siclink.exp84_forward_v1_twin.v3_decode import decode_blocks

assert ALLOW_KAGGLE_SUBMIT is False

import scripts.run_exp85_refit2748 as R  # original generator functions

REPO = find_repo_root()
OUT = REPO / "runs" / "exp149b_t1_r20_parity"
OUT.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|exp149b] {msg}", flush=True)


def main() -> dict:
    t0 = time.time()
    root = load_paths().official
    CACHE = R.CACHE
    pub = np.load(CACHE / "public_L79_R20.npz", allow_pickle=True)
    L79 = pub["logits"].astype(np.float32)
    util = pub["util"]
    msi = pub["msi"]
    ref = np.load(CACHE / "public_R20_choices.npz")
    ref_arm = ref["Arm_B_iso"].reshape(8, 340)
    ref_base = ref["exp79_base"].reshape(8, 340)

    selects = json.loads(R.S1_REPORT.read_text())["selects"]
    alphas = {m: selects["iso"][m]["alpha"] for m in ("mice1", "mice2")}
    log(f"alphas={alphas} S1_REPORT={R.S1_REPORT}")

    # Exactly as split_half_step0: v4 bag (CACHE_V4) + rel_v4_power05 (CACHE_S1)
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    n_units, n_sess = {}, {"mice1": 4, "mice2": 4}
    for mouse in ("mice1", "mice2"):
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == "session1")
        raw, _ = R.read_recording(root, e)
        n_units[mouse] = int(raw.shape[2])
    models, _holds = R.load_v4_models(n_units, n_sess)
    z = np.load(R.CACHE_S1 / "rel_v4_power05.npz")
    rel = {m: z[m].astype(np.float32) for m in ("mice1", "mice2")}
    g16_pub = np.load(CACHE / "g16_pub_hires.npy")
    blocks_meta = R.task1_block_order(root)
    log(f"loaded {len(models)} v4 models, rel sizes {{k: v.shape for k, v in rel.items()}}")

    L84 = R.twin_public_L84(models, g16_pub, root, blocks_meta, rel, slice(0, 20), torch.device("cpu"))
    L84s = R.scale_L84_per_block_dc(L84, L79)
    arm = R.fuse_iso(L79, L84s, alphas, msi)
    ch_arm = decode_blocks(arm, util)
    ch_base = decode_blocks(L79, util)

    match_arm = int((ch_arm == ref_arm).sum())
    match_base = int((ch_base == ref_base).sum())
    mis_per_block = (ch_arm != ref_arm).sum(1).tolist()
    log(f"Arm_B_iso reproduction vs reference: {match_arm}/2720 (mismatch per block {mis_per_block})")
    log(f"exp79_base reproduction vs reference: {match_base}/2720")

    report = {
        "experiment": "EXP149b_T1_R20_PARITY",
        "ALLOW_KAGGLE_SUBMIT": False,
        "alphas": alphas,
        "bag": "exp84_v4 (CACHE_V4) fold0..4",
        "rel": "rel_v4_power05 (CACHE_S1)",
        "reference": str(CACHE / "public_R20_choices.npz"),
        "match_arm_b_iso": match_arm,
        "match_exp79_base": match_base,
        "rows": 2720,
        "mismatch_per_block_arm_b_iso": mis_per_block,
        "parity_pass": match_arm == 2720,
        "wall_s": time.time() - t0,
    }
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"parity_pass={report['parity_pass']} wall={report['wall_s']:.1f}s")
    return report


if __name__ == "__main__":
    main()
