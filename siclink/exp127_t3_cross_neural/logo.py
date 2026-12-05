"""Dual closed-form Leave-One-Glyph-Out Ridge on unit-trace multi-kernel Grams."""
from __future__ import annotations

import numpy as np


def unit_trace_gram(X: np.ndarray) -> np.ndarray:
    """X (G,D) → unit-trace PSD Gram K=XXᵀ / tr(XXᵀ)."""
    X = np.asarray(X, np.float64)
    K = X @ X.T
    tr = float(np.trace(K))
    if tr < 1e-12:
        return np.eye(len(X), dtype=np.float64)
    return K / tr


def dual_logo_ridge(K: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """
    Dual LOGO ridge: H = K (K + λI)^{-1};
    Ŷ_logo = (H Y − diag(H)[:,None] * Y) / (1 − diag(H)[:,None]).
    K (G,G) PSD, Y (G,D). Returns (G,D).
    """
    K = np.asarray(K, np.float64)
    Y = np.asarray(Y, np.float64)
    G = K.shape[0]
    assert K.shape == (G, G) and Y.shape[0] == G
    A = K + float(lam) * np.eye(G)
    # H = K A^{-1}; Ŷ_logo = (HY − diag(H)Y)/(1−diag(H))
    A_inv = np.linalg.inv(A)
    H = K @ A_inv
    d = np.clip(np.diag(H), 0.0, 1.0 - 1e-8)
    HY = H @ Y
    return (HY - d[:, None] * Y) / (1.0 - d[:, None])


def combine_kernels(weights: dict[str, float], kernels: dict[str, np.ndarray]) -> np.ndarray:
    """Σ_k w_k K_k with w≥0; renormalize weights to sum 1 if needed."""
    keys = [k for k in weights if weights[k] > 0 and k in kernels]
    assert keys, "all kernel weights zero"
    wsum = sum(weights[k] for k in keys)
    K = None
    for k in keys:
        term = (weights[k] / wsum) * kernels[k]
        K = term if K is None else K + term
    return K
