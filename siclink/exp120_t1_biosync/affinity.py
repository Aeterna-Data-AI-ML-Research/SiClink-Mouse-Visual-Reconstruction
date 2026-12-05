"""Biological affinity: same-unit within-mouse + pooled-R16 rCCA cross-mouse."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, svd


def row_l2norm(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float64)
    n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    return X / n


def standardize_rows(X: np.ndarray) -> np.ndarray:
    """Zero-mean unit-std across the 340 query rows, per feature."""
    X = np.asarray(X, np.float64)
    mu = X.mean(0, keepdims=True)
    sd = X.std(0, keepdims=True) + 1e-8
    return (X - mu) / sd


def within_affinity(X_a: np.ndarray, X_b: np.ndarray) -> np.ndarray:
    """raw_aff[b←a] = row_l2norm(X_b) @ row_l2norm(X_a).T after per-block standardize."""
    Za = row_l2norm(standardize_rows(X_a))
    Zb = row_l2norm(standardize_rows(X_b))
    return Zb @ Za.T


def _whiten_inv_sqrt(C: np.ndarray, reg: float) -> np.ndarray:
    C = 0.5 * (C + C.T) + reg * np.eye(C.shape[0])
    w, V = eigh(C)
    w = np.clip(w, 1e-8, None)
    return (V * (1.0 / np.sqrt(w))) @ V.T


def fit_rcca(X1: np.ndarray, X2: np.ndarray, reg: float, K: int):
    """Symmetric rCCA via SVD of whitened cross-cov. Returns U,V,sigma (top K)."""
    X1 = np.asarray(X1, np.float64)
    X2 = np.asarray(X2, np.float64)
    X1 = X1 - X1.mean(0)
    X2 = X2 - X2.mean(0)
    n = len(X1)
    C11 = (X1.T @ X1) / max(n - 1, 1)
    C22 = (X2.T @ X2) / max(n - 1, 1)
    C12 = (X1.T @ X2) / max(n - 1, 1)
    W1 = _whiten_inv_sqrt(C11, reg)
    W2 = _whiten_inv_sqrt(C22, reg)
    M = W1 @ C12 @ W2
    U, s, Vt = svd(M, full_matrices=False)
    K = min(K, len(s))
    U_k = W1 @ U[:, :K]
    V_k = W2 @ Vt[:K].T
    return U_k, V_k, s[:K].astype(np.float64)


def project_rcca(X: np.ndarray, W: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float64)
    X = X - X.mean(0)
    return (X @ W) * sigma[None]


def cross_affinity(Z_a: np.ndarray, Z_b: np.ndarray) -> np.ndarray:
    return row_l2norm(Z_b) @ row_l2norm(Z_a).T


def rcca_cv_top1(X1: np.ndarray, X2: np.ndarray, reg: float, K: int, n_folds: int = 5, seed: int = 120) -> float:
    """5-fold CV Top-1 retrieval on seen glyphs (X1→X2 direction)."""
    rng = np.random.default_rng(seed)
    n = len(X1)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_folds)
    hits = []
    for fi in range(n_folds):
        te = folds[fi]
        tr = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
        U, V, s = fit_rcca(X1[tr], X2[tr], reg, K)
        Z1 = project_rcca(X1[te], U, s)
        Z2 = project_rcca(X2[te], V, s)
        # retrieve te rows: match Z1[i] to Z2 bank of te
        A = row_l2norm(Z1) @ row_l2norm(Z2).T
        hits.append(float((A.argmax(1) == np.arange(len(te))).mean()))
    return float(np.mean(hits))
