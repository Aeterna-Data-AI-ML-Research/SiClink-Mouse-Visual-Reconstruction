#!/usr/bin/env python3
"""CPU vs CUDA OCF parity + optional exact neighbor bank. ALLOW_KAGGLE_SUBMIT=False."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources" / "participant_package_en"))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.features import load_pictures  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--n-pairs", type=int, default=256)
    ap.add_argument("--build-bank", action="store_true")
    ap.add_argument("--top-k", type=int, default=128)
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    paths = load_paths(ROOT)
    root = paths.official if args.official else paths.demo
    if not (root / "catalog.json").exists():
        # fall back to relative under cwd
        root = Path("data/official_dataset" if args.official else "data/demo_dataset")

    from src.ocf.score import score as ocf_score

    pics = binarize_glyphs(load_pictures(root))
    g = len(pics)
    rng = np.random.default_rng(0)
    n = min(args.n_pairs, g * (g - 1) // 2)
    pairs = []
    while len(pairs) < n:
        i, j = int(rng.integers(0, g)), int(rng.integers(0, g))
        if i != j:
            pairs.append((i, j))
    pairs = pairs[:n]
    a = pics[[p[0] for p in pairs]]
    b = pics[[p[1] for p in pairs]]

    t0 = time.perf_counter()
    cpu = np.asarray(ocf_score(a.astype(np.float32) / 255.0, (b >= 128).astype(np.float32), device="cpu"), dtype=np.float64)
    t_cpu = time.perf_counter() - t0
    t0 = time.perf_counter()
    cuda = np.asarray(ocf_score(a.astype(np.float32) / 255.0, (b >= 128).astype(np.float32), device="cuda", batch_size=32), dtype=np.float64)
    t_cuda = time.perf_counter() - t0

    diff = np.abs(cpu - cuda)
    report = {
        "allow_kaggle_submit": False,
        "n_pairs": n,
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "cpu_sec": t_cpu,
        "cuda_sec": t_cuda,
        "cpu_imgs_per_sec": n / max(t_cpu, 1e-9),
        "cuda_imgs_per_sec": n / max(t_cuda, 1e-9),
        "parity_ok": bool(diff.max() < 1e-3 or np.allclose(cpu, cuda, atol=1e-2, rtol=1e-3)),
    }
    out_dir = paths.reports if paths.reports.exists() else Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ocf_cuda_parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if not report["parity_ok"]:
        raise SystemExit("OCF CUDA parity failed")

    if args.build_bank:
        # Approx neighbors via Soft-IoU-ish pixel overlap, then exact CUDA OCF for top-k
        cache = Path(".cache_tmp")
        cache.mkdir(parents=True, exist_ok=True)
        bank_path = cache / "exact_cuda_ocf_bank.npz"
        print(f"building exact CUDA neighbor bank G={g} top_k={args.top_k}", flush=True)
        flat = (pics.astype(np.float32) / 255.0).reshape(g, -1)
        # cheap cosine on flattened binary for neighbor shortlist
        fn = flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)
        # process in chunks to limit RAM
        top_i, top_j, top_v = [], [], []
        t_bank = time.perf_counter()
        bs = 64
        for start in range(0, g, bs):
            stop = min(g, start + bs)
            sim = fn[start:stop] @ fn.T
            for local, gi in enumerate(range(start, stop)):
                sim[local, gi] = -1
                nbr = np.argpartition(-sim[local], args.top_k)[: args.top_k]
                # exact OCF vs neighbors
                pred = np.repeat(pics[gi][None], len(nbr), 0).astype(np.float32) / 255.0
                gt = (pics[nbr] >= 128).astype(np.float32)
                vals = np.asarray(ocf_score(pred, gt, device="cuda", batch_size=32), dtype=np.float32)
                for j, v in zip(nbr.tolist(), vals.tolist()):
                    a_, b_ = (gi, int(j)) if gi < j else (int(j), gi)
                    top_i.append(a_)
                    top_j.append(b_)
                    top_v.append(float(v))
            print(f"  bank rows {stop}/{g}", flush=True)
        # dedupe pairs keep max
        best = {}
        for i, j, v in zip(top_i, top_j, top_v):
            key = (i, j)
            if key not in best or v > best[key]:
                best[key] = v
        ii = np.array([k[0] for k in best], np.int32)
        jj = np.array([k[1] for k in best], np.int32)
        vv = np.array([best[k] for k in best], np.float32)
        np.savez_compressed(bank_path, i=ii, j=jj, v=vv, g=np.array([g]), top_k=np.array([args.top_k]))
        print(f"wrote {bank_path} n_pairs={len(vv)} in {time.perf_counter()-t_bank:.1f}s", flush=True)


if __name__ == "__main__":
    main()
