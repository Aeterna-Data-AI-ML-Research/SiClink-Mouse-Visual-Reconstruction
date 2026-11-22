#!/usr/bin/env python3
"""Stage 0: anchor SHA, asymmetric exact-OCF bank seed, exp03 floor verify. Timeout ~20 min."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COPYFILE_DISABLE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from _common import (  # noqa: E402
    ANCHOR_KAGGLE,
    ANCHOR_PNG,
    ANCHOR_SHA_PREFIX,
    CACHE,
    FLOORS,
    OUT,
    dump_json,
    equal_mean,
    log,
    setup,
    sha256_file,
    update_state,
)


def main() -> int:
    setup()
    t0 = time.perf_counter()
    update_state(stage="0", status="running")
    log("=== Stage 0 start ===")

    assert ANCHOR_PNG.exists(), f"missing {ANCHOR_PNG}"
    assert ANCHOR_KAGGLE.exists(), f"missing {ANCHOR_KAGGLE}"
    ksha = sha256_file(ANCHOR_KAGGLE)
    assert ksha.startswith(ANCHOR_SHA_PREFIX), f"SHA mismatch {ksha[:16]} vs {ANCHOR_SHA_PREFIX}"
    log(f"anchor kaggle SHA OK {ksha[:16]}…")

    from siclink.features import load_pictures
    from siclink.metrics import eval_ocf_uint8
    from siclink.ocf_bank import ExactPairOCFMemo
    from siclink.paths import load_paths, resolve_official_root
    from siclink.postprocess import binarize_glyphs

    paths = load_paths(ROOT)
    demo_pics = binarize_glyphs(load_pictures(paths.demo))
    sc = float(eval_ocf_uint8(demo_pics[0:1], demo_pics[0:1], device="cpu")[0])
    assert abs(sc - 100.0) < 1e-3, sc
    log(f"demo smoke OCF(self)= {sc}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    G = len(bin_pics)
    assert G == 2748
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    memo.seed_from_neighbors(ROOT / ".cache_tmp" / "exact_ocf_neighbors.npz", n_glyphs=G)
    for i in range(G):
        memo.set(i, i, 100.0)

    sp = ROOT / ".cache_tmp" / "exp03" / f"S_pair_unaligned_G{G}.npz"
    S = np.load(sp)["S_pair"].astype(np.float32)
    top96_path = CACHE / "top96_neighbors.npz"
    if not top96_path.exists():
        log("building Soft-IoU top-96 neighbor index…")
        nbr = np.empty((G, 96), np.int32)
        for i in range(G):
            row = S[i].copy()
            row[i] = -1.0
            nbr[i] = np.argpartition(-row, 96)[:96]
        np.savez_compressed(top96_path, nbr=nbr)
    else:
        nbr = np.load(top96_path)["nbr"]
    log(f"top96 bank shape={nbr.shape}")

    budget = 12 * 60
    t_ex = time.perf_counter()
    filled = 0
    rng = np.random.default_rng(0)
    order = rng.permutation(G)
    for i in order:
        if time.perf_counter() - t_ex > budget:
            break
        for j in nbr[int(i), :16]:
            j = int(j)
            if memo.get(int(i), j) is not None:
                continue
            sc = float(eval_ocf_uint8(bin_pics[int(i)][None], bin_pics[j][None], device="cpu")[0])
            memo.set(int(i), j, sc)
            filled += 1
            if filled % 200 == 0:
                memo.save()
                log(f"  exact filled={filled} memo_n={len(memo)}")
    memo.save()
    log(f"exact bank filled_new={filled} memo_n={len(memo)}")

    m03 = json.loads((ROOT / "runs" / "exp03_inductive" / "metrics.json").read_text())
    f0 = m03["folds"]["fold0"]["pipelines"]["exp03"]
    f1 = m03["folds"]["fold1"]["pipelines"]["exp03"]
    s1 = 0.5 * (f0["S1"] + f1["S1"])
    s2 = 0.5 * (f0["S2"] + f1["S2"])
    s3 = 0.5 * (f0["S3"] + f1["S3"])
    repro = {
        "fold0": {k: f0[k] for k in ("S1", "S2", "S3", "equal_mean")},
        "fold1": {k: f1[k] for k in ("S1", "S2", "S3", "equal_mean")},
        "two_fold": {"S1": s1, "S2": s2, "S3": s3, "equal_mean": equal_mean(s1, s2, s3)},
        "match_floors": {
            "S1": abs(s1 - FLOORS["S1"]) < 1e-4,
            "S2": abs(s2 - FLOORS["S2"]) < 1e-4,
            "S3": abs(s3 - FLOORS["S3"]) < 1e-4,
        },
    }
    assert all(repro["match_floors"].values()), repro
    np.savez_compressed(CACHE / "S_soft_iou.npz", S=S)

    out = {
        "stage": 0,
        "elapsed_sec": time.perf_counter() - t0,
        "anchor_sha256": ksha,
        "memo_n": len(memo),
        "exact_filled_new": filled,
        "exp03_reproduced": repro,
        "cache": str(CACHE),
    }
    dump_json(OUT / "stage0.json", out)
    update_state(stage="0", status="done", stage0=out)
    log(f"=== Stage 0 done in {out['elapsed_sec']:.1f}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
