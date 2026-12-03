"""Precision-whitened Σ⁻¹ + Poisson scoring for ST-TwinV5 templates."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve


def within_cov(X, shrink=0.35, eps=0.03):
    """X: (G,R,D) → within-repeat residual cov."""
    m = X.mean(1, keepdims=True)
    e = (X - m).reshape(-1, X.shape[-1])
    cov = e.T @ e / max(len(e) - 1, 1)
    cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov)) + eps * np.eye(len(cov))
    return cov.astype(np.float64)


def mahalanobis_ll(query, templates, cov):
    """query (G,D), templates (G,D) or (N_gal,D) → (G, N_gal) LL."""
    Prec_T = solve(cov, templates.T, assume_a="pos")  # (D, Ng)
    return (query @ Prec_T - 0.5 * np.sum(templates.T * Prec_T, axis=0)).astype(np.float32)


def poisson_ll(query_counts, templates, gain=True):
    """Spatiotemporal Poisson LL with optional 1D gain."""
    # query/templates: (G, D) flattened U*T
    q = np.maximum(query_counts, 0).astype(np.float64)
    t = np.maximum(templates, 1e-4).astype(np.float64)
    if gain:
        # per-query scalar gain
        g = (q.mean(1) + 1e-3) / (t.mean(1) + 1e-3)
        g = np.clip(g, 0.25, 4.0)
        t = t * g[:, None]
    # LL = sum q log t - t
    # For assignment matrix: q_i vs t_j
    # Use: q @ log(t).T - sum(t,1)
    return (q @ np.log(t).T - t.sum(1)[None, :]).astype(np.float32)


def std_match(A, B):
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    return ((A - A.mean(1, keepdims=True)) * (B.std(1, keepdims=True) / (A.std(1, keepdims=True) + 1e-6))).astype(np.float32)


def flatten_ut(X):
    """(G,U,T) or (G,R,U,T) → mean over R if present, flatten U*T."""
    X = np.asarray(X, np.float32)
    if X.ndim == 4:
        X = X.mean(1)
    return X.reshape(X.shape[0], -1)


def anscombe_windows(raw, windows=None):
    """raw (G,R,U,Tbins25) → (G,R,U,8) approx exp74 centers."""
    # Use 8 overlapping windows on 25 bins
    if windows is None:
        centers = np.arange(1, 25, 3)[:8]
        # simple sum windows around centers
        out = []
        for c in centers:
            a, b = max(0, c - 1), min(25, c + 2)
            out.append(raw[..., a:b].sum(-1))
        return np.sqrt(np.stack(out, -1) + 0.375).astype(np.float32)
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    return np.sqrt(counts + 0.375).astype(np.float32)
