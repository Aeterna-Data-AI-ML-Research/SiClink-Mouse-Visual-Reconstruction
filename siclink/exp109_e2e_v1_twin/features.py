"""Active-crop 48×48 multi-channel glyph tensors for EXP109."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


def build_X_img(crisp64: np.ndarray, fit_idx: np.ndarray) -> np.ndarray:
    """crisp (G,64,64) → X (G,13,48,48); OCF channels standardized on fit_idx."""
    assert crisp64.shape[1:] == (64, 64)
    G = len(crisp64)
    crop = crisp64[:, 8:56, 8:56].astype(np.float32)
    # ink outside crop must be tiny
    border = crisp64.copy()
    border[:, 8:56, 8:56] = 0
    frac_out = float(border.sum() / max(crisp64.sum(), 1e-6))
    assert frac_out < 0.005, frac_out

    chans = [crop]
    for sigma in (1.0, 2.0, 4.0):
        for a in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            maps = np.empty((G, 48, 48), np.float32)
            c, s = np.cos(a), np.sin(a)
            for i in range(G):
                sm = gaussian_filter(crop[i], sigma=sigma, mode="nearest")
                gy, gx = np.gradient(sm)
                gyy, _ = np.gradient(gy)
                gxy, gxx = np.gradient(gx)
                v = c * c * gxx + 2 * s * c * gxy + s * s * gyy
                maps[i] = (v * v).astype(np.float32)
            chans.append(maps)
    X = np.stack(chans, 1)  # G,13,48,48
    # standardize chans 1..12 on fit
    for c in range(1, 13):
        mu = X[fit_idx, c].mean()
        sd = max(float(X[fit_idx, c].std()), 1e-4)
        X[:, c] = (X[:, c] - mu) / sd
    return X.astype(np.float32)


def sta_masks_12(X_img: np.ndarray, Y: np.ndarray, fit_idx: np.ndarray) -> np.ndarray:
    """Per-neuron 12×12 STA from channel-0 ink pooled to 12×12 vs mean-|Y| over T on fit."""
    ink = X_img[fit_idx, 0]  # F,48,48
    ink12 = ink.reshape(len(fit_idx), 12, 4, 12, 4).mean((2, 4))  # F,12,12
    ink12 = ink12 - ink12.mean(0, keepdims=True)
    y = Y[fit_idx].mean(-1)  # F,U
    y = y - y.mean(0, keepdims=True)
    # STA[u] = sum_f y[f,u] * ink12[f]
    sta = np.einsum("fu,fhw->uhw", y, ink12)
    # normalize each
    n = np.linalg.norm(sta.reshape(len(sta), -1), axis=1) + 1e-6
    sta = sta / n[:, None, None]
    return sta.astype(np.float32)
