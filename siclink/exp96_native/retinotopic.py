"""Retinotopic zone kernels + RF estimation (reuse exp95_s2 feature caches)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from siclink.exp95_s2.features import (
    blend_kernels,
    estimate_rf_zones,
    flatten_zone,
    rbf_kernel_pair,
    zone_slices,
)


def load_F_ocf(cache_s2: Path, pix_uint8: np.ndarray | None = None) -> np.ndarray:
    path = cache_s2 / "F_ocf_ms.npz"
    if path.exists():
        return np.load(path)["F"].astype(np.float32)
    from siclink.exp95_s2.features import f_ocf_ms

    assert pix_uint8 is not None
    F = f_ocf_ms(pix_uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, F=F)
    return F


def within_session_time_components(day: np.ndarray) -> np.ndarray:
    """Within-session GEVP: signal=Var_glyph(means) vs noise=repeat residual.

    ``day`` shape (G, R, U, K). Avoids cross-day ``time_components`` which
    divides by ``len(days)-1`` and NaNs when only one session is available.
    """
    from scipy.linalg import eigh

    x = np.asarray(day, np.float64)
    centered = x - x.mean((0, 1))
    m = centered.mean(1)  # (G,U,K)
    n, r, d, k = x.shape
    e = (centered - m[:, None]).transpose(2, 0, 1, 3).reshape(d, -1, k)
    within = e.transpose(0, 2, 1) @ e / max(n * (r - 1), 1)
    m0 = m - m.mean(0)
    sig = (m0.transpose(1, 0, 2).reshape(d, n, k).transpose(0, 2, 1) @ m0.transpose(1, 0, 2).reshape(d, n, k)) / max(n, 1)
    filt = []
    for s, w in zip(sig, within):
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
        reg = 0.85 * w + 0.15 * np.diag(np.maximum(w.diagonal(), 1e-8)) + max(1e-6, 0.05 * np.trace(w) / k) * np.eye(k)
        val, vec = eigh((s + s.T) / 2, reg)
        filt.append(vec[:, -3:] * np.sqrt(np.clip(val[-3:], 0.006, 2)))
    return np.asarray(filt, np.float32)


def stock_plus_ret_kernel(K_stock: dict, F_ocf: np.ndarray, ids: np.ndarray, unknown: np.ndarray, beta: float) -> dict:
    """(1-β)·K_stock + β·mean_zone K_zone, preserving HA/HB."""
    if beta <= 0:
        return dict(K_stock)
    zones = zone_slices()
    Kz = []
    for sl in zones:
        k = rbf_kernel_pair(flatten_zone(F_ocf, sl), ids, unknown, lam=1.0)
        if "HA" in K_stock:
            k["HA"], k["HB"] = K_stock["HA"], K_stock["HB"]
        Kz.append(k)
    Km = blend_kernels(Kz, [1 / 9] * 9)
    out = blend_kernels([K_stock, Km], [1 - beta, beta])
    if "HA" in K_stock:
        out["HA"], out["HB"] = K_stock["HA"], K_stock["HB"]
    return out
