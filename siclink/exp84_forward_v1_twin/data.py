"""Glyph 13-ch tensors, spike-window counts, STA init (leak-safe)."""
from __future__ import annotations

import numpy as np
import torch

from siclink.losses import OrientedContourBank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

# 10 ms bins covering mice2 early transient (20–100) + mice1 wave (40–250)
WINDOWS = ((2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25))
N_WINDOWS = len(WINDOWS)
CROP = (slice(11, 54), slice(15, 53))


def window_counts(raw: np.ndarray) -> np.ndarray:
    """raw (..., U, Tbins) → (..., U, W) integer-ish non-neg counts (no standardization)."""
    parts = [raw[..., a:b].sum(-1) for a, b in WINDOWS]
    return np.stack(parts, axis=-1).astype(np.float32)


def build_glyph13(bin_u8: np.ndarray, device: torch.device) -> np.ndarray:
    """Crisp + 12 OCF contour maps; masked to active crop. Returns (G,13,64,64)."""
    bank = OrientedContourBank().to(device)
    crisp = (bin_u8 >= 128).astype(np.float32)
    with torch.no_grad():
        mag = bank.magnitudes(torch.from_numpy(crisp[:, None]).to(device)).cpu().numpy()
    g13 = np.concatenate([crisp[:, None], mag.astype(np.float32)], 1)
    mask = np.zeros_like(g13)
    mask[:, :, CROP[0], CROP[1]] = 1.0
    return (g13 * mask).astype(np.float32)


def sta_centers(
    counts: np.ndarray,
    glyph_ids: np.ndarray,
    glyph_ink: np.ndarray,
    *,
    max_samples: int = 12000,
) -> np.ndarray:
    """Spike-triggered average peak (y,x) on 64×64 ink. counts (N,U,*) or (N,U)."""
    if counts.ndim == 3:
        rates = counts.mean(-1)
    else:
        rates = counts
    N, U = rates.shape
    rng = np.random.default_rng(84)
    idx = np.arange(N) if N <= max_samples else rng.choice(N, max_samples, replace=False)
    ink = glyph_ink[glyph_ids[idx]]  # n,H,W
    peaks = np.zeros((U, 2), np.float32)
    for u in range(U):
        w = rates[idx, u].astype(np.float64)
        w = w - w.mean()
        if np.allclose(w, 0) or not np.isfinite(w).all():
            peaks[u] = [32.0, 34.0]  # crop center-ish
            continue
        sta = (w[:, None, None] * ink).sum(0)
        flat = int(np.argmax(sta))
        yy, xx = divmod(flat, sta.shape[1])
        peaks[u] = [float(yy), float(xx)]
    return peaks


def assert_sta_in_crop(peaks: np.ndarray) -> dict:
    y0, y1 = 11, 54
    x0, x1 = 15, 53
    ok_y = (peaks[:, 0] >= y0) & (peaks[:, 0] < y1)
    ok_x = (peaks[:, 1] >= x0) & (peaks[:, 1] < x1)
    finite = np.isfinite(peaks).all()
    inside = bool(ok_y.all() and ok_x.all() and finite)
    # soft fail → clip and report
    clipped = peaks.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], y0, y1 - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], x0, x1 - 1)
    return {
        "ok": inside,
        "n_outside": int((~ok_y | ~ok_x).sum()),
        "has_nan": bool(not finite),
        "peaks": clipped,
    }


def reliability_from_repeats(counts_a: np.ndarray, counts_b: np.ndarray) -> np.ndarray:
    """Per-unit nonneg reliability from split-half correlation. counts (N,U,T)."""
    a = counts_a.reshape(len(counts_a), counts_a.shape[1], -1).mean(-1)
    b = counts_b.reshape(len(counts_b), counts_b.shape[1], -1).mean(-1)
    U = a.shape[1]
    r = np.zeros(U, np.float64)
    for u in range(U):
        if a[:, u].std() < 1e-8 or b[:, u].std() < 1e-8:
            continue
        r[u] = np.corrcoef(a[:, u], b[:, u])[0, 1]
    r = np.nan_to_num(np.maximum(r, 0.0), nan=0.0, posinf=0.0, neginf=0.0) ** 0.5
    if r.sum() < 1e-8:
        return np.ones(U, np.float32)
    out = (r / r.mean()).astype(np.float32)
    return np.clip(np.nan_to_num(out, nan=1.0), 0.05, 10.0)
