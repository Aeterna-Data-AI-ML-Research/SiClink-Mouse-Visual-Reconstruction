"""Shared helpers for EXP98 (anti-shortcut)."""
from __future__ import annotations

import gc
import time
from pathlib import Path

import numpy as np

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
OUT = ROOT / "runs/exp98_truth"
CACHE = ROOT / ".cache_tmp/exp98_truth"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e98] {msg}", flush=True)


def empty():
    gc.collect()


def paired_z(a, b, seed=98):
    from siclink.paired_gate import paired_sample_bootstrap_z

    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    assert a.shape == b.shape and a.size > 10, (a.shape, b.shape)
    return paired_sample_bootstrap_z(a, b, seed=seed)


def corr_dc(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def std_match(A, B):
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    return (A - A.mean(1, keepdims=True)) * (B.std(1, keepdims=True) / (A.std(1, keepdims=True) + 1e-6))


def load_cand_bits():
    import base64
    import zlib

    p = ROOT / "siclink/exp28_krr_assign/data/CAND_BITS.b64"
    buf = zlib.decompress(base64.b64decode(p.read_text().strip()))
    return (np.unpackbits(np.frombuffer(buf, "B")).reshape(340, 64, 64) * 255).astype(np.uint8)


def read_rec(root, entry):
    from siclink.exp28_krr_assign.baseline import load_block

    d = load_block(root / entry["path"], entry["n_units"], windows=[(i, i + 1) for i in range(25)])
    bins = d["X"].reshape(-1, entry["n_units"], 25)
    order = np.lexsort((d["ids"].astype(str), d["y"]))
    return bins[order].reshape(2748, 4, entry["n_units"], 25)


def selective_anscombe(raw, unit_w=None):
    """Selective 40–250 ms windows (drop 30–40 ms flash): bins 1..7 of 25×30ms ≈ 30–240ms; use 2..8."""
    # bins: 0=0-30, 1=30-60, 2=60-90, ... user wants 40-250 → approx bins 2..8
    windows = [(2, 4), (4, 6), (6, 8), (8, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    if unit_w is not None:
        counts = counts * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def csls(A, B, beta=0.25):
    A = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    S = A @ B.T
    return (S - beta * S.mean(1, keepdims=True) - beta * S.mean(0, keepdims=True)).astype(np.float32)


def bbox_stats(pix_u8: np.ndarray) -> dict:
    ink_fracs, bboxes, cents = [], [], []
    for im in pix_u8:
        m = im >= 128
        ink_fracs.append(float(m.mean()))
        ys, xs = np.where(m)
        if len(ys) == 0:
            bboxes.append([32, 32, 32, 32])
            cents.append((32.0, 32.0))
        else:
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
            bboxes.append([y0, y1, x0, x1])
            cents.append((float(ys.mean()), float(xs.mean())))
    bb = np.asarray(bboxes, float)
    ce = np.asarray(cents, float)
    return dict(
        mean_ink=float(np.mean(ink_fracs)),
        median_bbox=np.median(bb, 0).tolist(),
        mean_centroid=ce.mean(0).tolist(),
    )
