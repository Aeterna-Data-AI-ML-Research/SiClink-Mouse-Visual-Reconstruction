"""Exact quadratic Gaussian LL + global-scalar normalization (no row_z)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve


def exact_quad_ll(Q: np.ndarray, T: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Exact Gaussian LL up to query-only constant: Q A Tᵀ − ½ diag(T A Tᵀ)."""
    AT = T @ A
    return Q @ AT.T - 0.5 * (AT * T).sum(axis=1)[None, :]


def global_norm(L: np.ndarray) -> tuple[np.ndarray, float]:
    x = L - L.mean(axis=1, keepdims=True)
    scale = max(float(np.median(x.std(axis=1))), 1e-6)
    return x / scale, scale


def brute_quad_pair(Qi, Tj, A) -> float:
    d = Qi - Tj
    return float(-0.5 * d @ A @ d + 0.5 * Qi @ A @ Qi)


def unit_test_quad_ll(Q, T, A, n=20, seed=0) -> float:
    rng = np.random.default_rng(seed)
    L = exact_quad_ll(Q, T, A)
    errs = []
    for _ in range(n):
        i = int(rng.integers(0, len(Q)))
        j = int(rng.integers(0, len(T)))
        errs.append(abs(float(L[i, j]) - brute_quad_pair(Q[i], T[j], A)))
    return float(max(errs))


def build_A_session(cov_s: np.ndarray, mean_cov: np.ndarray) -> np.ndarray:
    """Σ = 0.5 cov_s + 0.5 mean_cov; GaussianEncoder-style reg → A = Σ⁻¹."""
    cov = 0.5 * cov_s + 0.5 * mean_cov
    cov = 0.6 * cov + 0.4 * np.diag(np.maximum(np.diag(cov), 0.1)) + 0.03 * np.eye(len(cov))
    return solve(cov, np.eye(len(cov)), assume_a="pos")


def within_cov(Y_reps: np.ndarray) -> np.ndarray:
    """Y_reps (G,R,D) → within-glyph residual cov (D,D)."""
    G, R, D = Y_reps.shape
    m = Y_reps.mean(1)
    e = (Y_reps - m[:, None]).reshape(-1, D)
    return (e.T @ e) / (G * (R - 1))


def build_A_unlabeled(Y_reps: np.ndarray) -> np.ndarray:
    """Unlabeled within-rep Σ → A (score_time-style reg)."""
    c = within_cov(Y_reps)
    c = 0.55 * c + 0.45 * np.diag(c.diagonal()) + max(0.025, 0.2 * float(np.median(np.diag(c)))) * np.eye(len(c))
    return solve(c, np.eye(len(c)), assume_a="pos")
