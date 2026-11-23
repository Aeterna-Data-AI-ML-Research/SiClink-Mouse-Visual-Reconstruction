"""Strictly inductive per-(mouse, session) RankGauss fit/apply.

Train quantiles fit on train[mouse, session] only; Val-S1/S3 transform
single samples against those frozen quantiles (no 340-glyph subset bias).
Unseen cross-day Val-S2 / test task2 use block-own RankGauss only.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def rank_gauss_fit(x: np.ndarray, eps: float = 1e-6) -> dict:
    """Fit per-feature empirical CDF from train matrix (N, F). Stores sorted cols."""
    x = np.asarray(x, dtype=np.float64)
    n, f = x.shape
    # vectorized sort along samples
    cols = np.sort(x, axis=0)  # (N, F)
    return {"cols": cols, "n": int(n), "eps": float(eps)}


def rank_gauss_apply(x: np.ndarray, fit: dict) -> np.ndarray:
    """Apply frozen train RankGauss to new rows (M, F) — column loop but searchsorted only."""
    x = np.asarray(x, dtype=np.float64)
    m, f = x.shape
    cols = fit["cols"]
    assert cols.shape[1] == f
    n = fit["n"]
    eps = fit["eps"]
    out = np.empty((m, f), dtype=np.float64)
    # batch by feature chunks for cache locality
    for j0 in range(0, f, 64):
        j1 = min(f, j0 + 64)
        for j in range(j0, j1):
            ranks = np.searchsorted(cols[:, j], x[:, j], side="left").astype(np.float64) + 0.5
            ranks = np.clip(ranks, 0.5, n + 0.5)
            p = np.clip(ranks / (n + 1.0), eps, 1.0 - eps)
            out[:, j] = norm.ppf(p)
    return out.astype(np.float32)


def rank_gauss_block_own(x: np.ndarray) -> np.ndarray:
    """Within-block RankGauss (for unseen cross-day sessions only)."""
    from siclink.whitened_features import rank_gauss_block

    return rank_gauss_block(x)
