"""Y9 session banks, Ledoit-Wolf Σ^{-1/2}, and closed-form LOGO KRR-Y9 (zero self-glyph leak)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, solve


def lw_shrink_safe(Y_reps: np.ndarray) -> float:
    """Ledoit-Wolf α WITHOUT broken min(β,δ)→1/N floor; clamp [0.01, 0.90]."""
    G, R, D = Y_reps.shape
    m = Y_reps.mean(1)
    e = (Y_reps - m[:, None]).reshape(-1, D) * np.sqrt(R / (R - 1.0))
    n, p = e.shape
    emp = (e.T @ e) / n
    mu = float(np.trace(emp) / p)
    delta = float(np.sum((emp - mu * np.eye(p)) ** 2))
    X2 = e**2
    beta = float(np.sum(X2.T @ X2) / n - np.sum(emp**2))
    alpha = 0.0 if delta < 1e-18 else float(beta / (n * delta))
    return float(np.clip(alpha, 0.01, 0.90))


def fit_sigma_invsqrt(Y_reps: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """
    Y_reps (G,R,D) → (W=Σ^{-1/2} (D,D), shrink, cov).
    Residuals use Bessel correction; LW shrinkage on empirical cov.
    """
    G, R, D = Y_reps.shape
    assert R >= 2, R
    m = Y_reps.mean(1)
    e = (Y_reps - m[:, None]).reshape(-1, D) * np.sqrt(R / (R - 1.0))
    n = e.shape[0]
    emp = (e.T @ e) / n
    shrink = lw_shrink_safe(Y_reps)
    mu = float(np.trace(emp) / D)
    cov = (1.0 - shrink) * emp + shrink * (mu * np.eye(D))
    # Σ^{-1/2} via eigh
    evals, evecs = eigh(cov)
    evals = np.maximum(evals, 1e-6)
    W = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    return W.astype(np.float64), float(shrink), cov.astype(np.float64)


def dual_logo_ridge(K: np.ndarray, Y: np.ndarray, lam: float) -> np.ndarray:
    """Closed-form LOGO (leave-one-glyph-out) ridge: Ŷ_i = predict without glyph i."""
    G = K.shape[0]
    assert Y.shape[0] == G
    A = K + lam * np.eye(G, dtype=np.float64)
    H = K @ solve(A, np.eye(G, dtype=np.float64), assume_a="pos")
    d = np.clip(np.diag(H), 0.0, 1.0 - 1e-8)
    return (H @ Y - d[:, None] * Y) / (1.0 - d[:, None])


def logo_krr_y9(
    K: np.ndarray,
    Y_emp: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Visual-kernel LOGO KRR templates for empirical Y (G,D)."""
    return dual_logo_ridge(np.asarray(K, np.float64), np.asarray(Y_emp, np.float64), float(lam)).astype(
        np.float32
    )


def zscore_fit(Y: np.ndarray, fit_mask_reps: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Y (G,R,D) → standardized copy, mu, sd fitted on all glyphs × fit reps (or all reps).
    """
    Y = np.asarray(Y, np.float64)
    if fit_mask_reps is None:
        pool = Y.reshape(-1, Y.shape[-1])
    else:
        pool = Y[:, fit_mask_reps].reshape(-1, Y.shape[-1])
    mu = pool.mean(0)
    sd = np.maximum(pool.std(0), 1e-3)
    return ((Y - mu) / sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def flatten_U9(Y_U9: np.ndarray) -> np.ndarray:
    """(G,R,U,9) or (G,U,9) → (G,R,D) or (G,D)."""
    if Y_U9.ndim == 4:
        G, R, U, T = Y_U9.shape
        return Y_U9.reshape(G, R, U * T)
    G, U, T = Y_U9.shape
    return Y_U9.reshape(G, U * T)


def soft_ocf_targets(util: np.ndarray, topk: int = 50, T: float = 8.0) -> np.ndarray:
    """
    Off-diagonal top-k utility soft targets (G,G), diag forced 0, rows sum to 1 over off-diag mass.
    """
    U = np.asarray(util, np.float64).copy()
    G = U.shape[0]
    np.fill_diagonal(U, -np.inf)
    # keep topk per row
    idx = np.argpartition(-U, topk, axis=1)[:, :topk]
    rows = np.arange(G)[:, None]
    mask = np.zeros_like(U, dtype=bool)
    mask[rows, idx] = True
    logits = np.full_like(U, -1e9)
    logits[mask] = U[mask] / T
    # softmax over off-diag topk
    logits = logits - logits.max(1, keepdims=True)
    e = np.exp(logits)
    e[~mask] = 0.0
    e = e / np.maximum(e.sum(1, keepdims=True), 1e-12)
    np.fill_diagonal(e, 0.0)
    assert np.allclose(np.diag(e), 0.0)
    return e.astype(np.float32)
