"""EXP84_v4 data: W28(+early) windows, 16-ch full-canvas→48×48 crop, STA in crop coords."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from siclink.losses import OrientedContourBank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

# W28 (oracle) ∪ early 20–40 ms transient (mice2 ~39 ms)
WINDOWS = (
    (2, 4),
    (4, 6),
    (6, 8),
    (8, 10),
    (10, 13),
    (13, 17),
    (17, 25),
)
N_WINDOWS = len(WINDOWS)
# Phase0: tightest even crop with 0 ink loss
CROP_YX = (8, 56, 8, 56)  # y0,y1,x0,x1
H_C = CROP_YX[1] - CROP_YX[0]  # 48
W_C = CROP_YX[3] - CROP_YX[2]  # 48
N_CH = 16  # crisp + 3 blur + 12 contours


def window_counts(raw: np.ndarray) -> np.ndarray:
    parts = [raw[..., a:b].sum(-1) for a, b in WINDOWS]
    return np.stack(parts, axis=-1).astype(np.float32)


def _gaussian_blur_np(x: np.ndarray, sigma: float) -> np.ndarray:
    """x (G,H,W) float → blurred; separable via torch for speed."""
    t = torch.from_numpy(x[:, None].astype(np.float32))
    k = int(max(3, 2 * int(3 * sigma) + 1))
    if k % 2 == 0:
        k += 1
    coords = torch.arange(k, dtype=torch.float32) - k // 2
    g = torch.exp(-0.5 * (coords / sigma) ** 2)
    g = g / g.sum()
    kx = g.view(1, 1, 1, k)
    ky = g.view(1, 1, k, 1)
    t = F.conv2d(t, kx, padding=(0, k // 2))
    t = F.conv2d(t, ky, padding=(k // 2, 0))
    return t[:, 0].numpy().astype(np.float32)


def build_glyph16(bin_u8: np.ndarray, device: torch.device, *, chunk: int = 256) -> np.ndarray:
    """Crisp + σ∈{1,2,4} blurs + 12 OCF contours on full 64×64, then crop to (H_c,W_c).

    Returns (G, 16, H_c, W_c).
    """
    bank = OrientedContourBank().to(device)
    crisp = (np.asarray(bin_u8) >= 128).astype(np.float32)
    blurs = [_gaussian_blur_np(crisp, s) for s in (1.0, 2.0, 4.0)]
    mags = []
    with torch.no_grad():
        for i0 in range(0, len(crisp), chunk):
            x = torch.from_numpy(crisp[i0 : i0 + chunk, None]).to(device)
            mags.append(bank.magnitudes(x).cpu().numpy().astype(np.float32))
    mag = np.concatenate(mags, 0)
    full = np.concatenate([crisp[:, None], np.stack(blurs, 1), mag], 1)  # G,16,64,64
    y0, y1, x0, x1 = CROP_YX
    return full[:, :, y0:y1, x0:x1].astype(np.float32)


def sta_centers_yx_crop(
    counts: np.ndarray,
    glyph_ids: np.ndarray,
    glyph_ink_crop: np.ndarray,
    *,
    max_samples: int = 12000,
) -> np.ndarray:
    """Peaks (U,2) as (row=y, col=x) in cropped (H_c, W_c) coordinates."""
    rates = counts.mean(-1) if counts.ndim == 3 else counts
    N, U = rates.shape
    rng = np.random.default_rng(84)
    idx = np.arange(N) if N <= max_samples else rng.choice(N, max_samples, replace=False)
    ink = glyph_ink_crop[glyph_ids[idx]]
    peaks = np.zeros((U, 2), np.float32)
    cy, cx = (H_C - 1) / 2.0, (W_C - 1) / 2.0
    for u in range(U):
        w = rates[idx, u].astype(np.float64)
        w = w - w.mean()
        if not np.isfinite(w).all() or np.allclose(w, 0):
            peaks[u] = [cy, cx]
            continue
        sta = (w[:, None, None] * ink).sum(0)
        flat = int(np.argmax(sta))
        yy, xx = divmod(flat, sta.shape[1])
        peaks[u] = [float(yy), float(xx)]
    peaks[:, 0] = np.clip(peaks[:, 0], 0, H_C - 1)
    peaks[:, 1] = np.clip(peaks[:, 1], 0, W_C - 1)
    return peaks
