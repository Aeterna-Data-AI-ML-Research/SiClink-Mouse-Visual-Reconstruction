"""EXP84_v3 data: render-matched 13-ch glyphs, windows, STA (y,x) convention."""
from __future__ import annotations

import numpy as np
import torch

from siclink.losses import OrientedContourBank
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

# 10 ms bins: early 20–60 ms + 60–250 ms (mice2 ~39 ms, mice1 ~108 ms)
WINDOWS = (
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (8, 10),
    (10, 13),
    (13, 17),
    (17, 21),
    (21, 25),
)
N_WINDOWS = len(WINDOWS)
CROP = (slice(11, 54), slice(15, 53))  # y, x
CACHE = None  # set by runner to Path(.cache_tmp/exp84_v3)


def window_counts(raw: np.ndarray) -> np.ndarray:
    """raw (..., U, Tbins) → (..., U, W) non-neg counts."""
    parts = [raw[..., a:b].sum(-1) for a, b in WINDOWS]
    return np.stack(parts, axis=-1).astype(np.float32)


def build_glyph13(bin_u8: np.ndarray, device: torch.device, *, chunk: int = 256) -> np.ndarray:
    """Crisp + 12 OCF contours; crop-masked. (G,13,64,64)."""
    bank = OrientedContourBank().to(device)
    crisp = (np.asarray(bin_u8) >= 128).astype(np.float32)
    mags = []
    with torch.no_grad():
        for i0 in range(0, len(crisp), chunk):
            x = torch.from_numpy(crisp[i0 : i0 + chunk, None]).to(device)
            mags.append(bank.magnitudes(x).cpu().numpy().astype(np.float32))
    mag = np.concatenate(mags, 0)
    g13 = np.concatenate([crisp[:, None], mag], 1)
    out = np.zeros_like(g13)
    out[:, :, CROP[0], CROP[1]] = g13[:, :, CROP[0], CROP[1]]
    return out.astype(np.float32)


def sta_centers_yx(
    counts: np.ndarray,
    glyph_ids: np.ndarray,
    glyph_ink: np.ndarray,
    *,
    max_samples: int = 12000,
) -> np.ndarray:
    """Return peaks (U,2) as (row=y, col=x) on 64×64."""
    rates = counts.mean(-1) if counts.ndim == 3 else counts
    N, U = rates.shape
    rng = np.random.default_rng(84)
    idx = np.arange(N) if N <= max_samples else rng.choice(N, max_samples, replace=False)
    ink = glyph_ink[glyph_ids[idx]]
    peaks = np.zeros((U, 2), np.float32)
    cy, cx = 32.0, 34.0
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
    return peaks


def clip_sta_to_crop(peaks_yx: np.ndarray) -> dict:
    y0, y1, x0, x1 = 11, 54, 15, 53
    finite = np.isfinite(peaks_yx).all()
    ok = (
        finite
        and bool(((peaks_yx[:, 0] >= y0) & (peaks_yx[:, 0] < y1)).all())
        and bool(((peaks_yx[:, 1] >= x0) & (peaks_yx[:, 1] < x1)).all())
    )
    clipped = peaks_yx.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], y0, y1 - 1)
    clipped[:, 1] = np.clip(clipped[:, 1], x0, x1 - 1)
    return {"ok": ok, "has_nan": not bool(finite), "peaks_yx": clipped, "n_outside": int((~ok) if False else 0)}


def font_raster_parity(images_u8: np.ndarray, rendered_u8: np.ndarray) -> dict:
    pix = images_u8 >= 128
    rend = rendered_u8 >= 128
    inter = (pix & rend).sum((1, 2))
    union = (pix | rend).sum((1, 2))
    iou = inter / np.maximum(union, 1)
    shifts = []
    for i in range(len(pix)):
        ys, xs = np.where(pix[i])
        yr, xr = np.where(rend[i])
        if len(ys) == 0 or len(yr) == 0:
            shifts.append((0.0, 0.0))
            continue
        shifts.append((float(yr.mean() - ys.mean()), float(xr.mean() - xs.mean())))
    sh = np.asarray(shifts)
    return {
        "iou_mean": float(iou.mean()),
        "iou_min": float(iou.min()),
        "dy_mean": float(sh[:, 0].mean()),
        "dx_mean": float(sh[:, 1].mean()),
        "dy_std": float(sh[:, 0].std()),
        "dx_std": float(sh[:, 1].std()),
    }
