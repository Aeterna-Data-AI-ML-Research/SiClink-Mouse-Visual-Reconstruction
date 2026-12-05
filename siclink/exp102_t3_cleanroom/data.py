"""Fold-0 Task3 5ms tensors + leak-safe per-session normalization."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def load_5ms_session(root: Path, entry: dict) -> np.ndarray:
    """Return (2748, 4, U, 50) log-ready integer counts at 5 ms (spike//150)."""
    U = int(entry["n_units"])
    d = np.load(root / entry["path"])
    tp = d["trial_ptr"]
    nT = len(tp) - 1
    tr = np.repeat(np.arange(nT), np.diff(tp))
    tb = np.clip(d["spike_samples"] // 150, 0, 49)
    X = np.bincount(
        (tr * U + d["unit_index"].astype(np.int64)) * 50 + tb.astype(np.int64),
        minlength=nT * U * 50,
    ).reshape(nT, U, 50)
    y = np.asarray(d["target"], np.int64)
    ids = np.asarray(d["sample_ids"])
    order = np.lexsort((ids.astype(str), y))
    out = X[order].reshape(2748, 4, U, 50).astype(np.float32)
    assert out.shape == (2748, 4, U, 50)
    return out


def build_visual_features(pix_u8: np.ndarray) -> np.ndarray:
    """pix (G,64,64) uint8 → (G, F_v) 16×16 ink + multi-scale oriented energy."""
    G = len(pix_u8)
    x = (pix_u8.astype(np.float64) / 255.0)
    ink = x.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1)  # 256
    feats = [ink]
    # multi-scale σ∈{1,2,4}, orientations 0/45/90/135 via sobel-like filters
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float64)
    ky = kx.T
    k45 = np.array([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]], np.float64)
    k135 = np.array([[2, 1, 0], [1, 0, -1], [0, -1, -2]], np.float64)
    kernels = (kx, ky, k45, k135)
    for sig in (1.0, 2.0, 4.0):
        for k in kernels:
            e = np.zeros((G, 16, 16), np.float64)
            for i in range(G):
                blur = gaussian_filter(x[i], sigma=sig)
                # correlate
                from scipy.signal import convolve2d

                resp = convolve2d(blur, k, mode="same", boundary="symm")
                e[i] = np.abs(resp).reshape(64, 64).reshape(16, 4, 16, 4).mean((1, 3))
            feats.append(e.reshape(G, -1))
    V = np.concatenate(feats, 1)
    V = (V - V.mean(0)) / np.maximum(V.std(0), 1e-6)
    return V.astype(np.float32)


def build_visual_features_fast(pix_u8: np.ndarray) -> np.ndarray:
    """Faster vectorized visual features (same recipe, no per-glyph python loop)."""
    G = len(pix_u8)
    x = pix_u8.astype(np.float32) / 255.0
    ink = x.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1)
    feats = [ink]
    # simple gradient energy at 3 scales via gaussian + finite diff (vectorized)
    for sig in (1.0, 2.0, 4.0):
        blur = np.stack([gaussian_filter(x[i], sigma=sig) for i in range(G)], 0)
        gx = np.zeros_like(blur)
        gy = np.zeros_like(blur)
        gx[:, :, 1:-1] = blur[:, :, 2:] - blur[:, :, :-2]
        gy[:, 1:-1, :] = blur[:, 2:, :] - blur[:, :-2, :]
        for ang, (cx, cy) in enumerate(((1, 0), (0, 1), (0.707, 0.707), (0.707, -0.707))):
            resp = np.abs(cx * gx + cy * gy)
            e = resp.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1)
            feats.append(e)
    V = np.concatenate(feats, 1).astype(np.float64)
    V = (V - V.mean(0)) / np.maximum(V.std(0), 1e-6)
    return V.astype(np.float32)


def normalize_trials(
    counts: np.ndarray,
    train_reps: list[int],
    session_axis: int = 0,
) -> tuple[np.ndarray, dict]:
    """counts (S,G,4,U,50) → gain+log1p+per-(session,unit) z using train_reps ONLY.

    Returns X (S,G,4,U,50) float32 and stats dict.
    """
    assert counts.ndim == 5
    S, G, R, U, T = counts.shape
    assert R == 4 and T == 50
    out = np.zeros_like(counts, dtype=np.float32)
    stats = {}
    for s in range(S):
        c = counts[s]  # G,4,U,50
        totals = c.sum(axis=(2, 3))  # G,4
        train_tot = totals[:, train_reps].ravel()
        sess_mean = float(train_tot.mean()) + 1e-6
        gain = (totals / sess_mean).clip(0.3, 3.0)  # G,4
        x = np.log1p(c / gain[:, :, None, None])
        # per-unit stats from train reps only
        tr = x[:, train_reps]  # G,Rtr,U,50
        mu = tr.mean(axis=(0, 1, 3))  # U
        sd = tr.std(axis=(0, 1, 3)) + 1e-6
        xz = (x - mu[None, None, :, None]) / sd[None, None, :, None]
        out[s] = xz.astype(np.float32)
        stats[s] = dict(sess_mean=sess_mean, mu=mu.astype(np.float32), sd=sd.astype(np.float32))
    return out, stats


def flatten_trials(X: np.ndarray, reps: list[int]):
    """(S,G,4,U,50) → arrays X_flat (N,U,50), y (N,), sess (N,) for given reps."""
    S, G, R, U, T = X.shape
    xs, ys, ss = [], [], []
    for s in range(S):
        for r in reps:
            xs.append(X[s, :, r])  # G,U,50
            ys.append(np.arange(G, dtype=np.int64))
            ss.append(np.full(G, s, np.int64))
    return (
        np.concatenate(xs, 0).astype(np.float32),
        np.concatenate(ys, 0),
        np.concatenate(ss, 0),
    )
