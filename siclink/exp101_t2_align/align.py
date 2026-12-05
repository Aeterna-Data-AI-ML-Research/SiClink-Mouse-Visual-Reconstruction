"""Core soft-target cross-unit alignment (row-permutation equivariant)."""
from __future__ import annotations

import numpy as np


def anscombe_8win(raw: np.ndarray) -> np.ndarray:
    """raw (G,R,U,25) → (G,R,U,8) Anscombe windows (exp99 centers)."""
    centers = np.arange(1, 25, 3)[:8]
    out = []
    for c in centers:
        a, b = max(0, c - 1), min(25, c + 2)
        out.append(raw[..., a:b].sum(-1))
    return np.sqrt(np.stack(out, -1) + 0.375).astype(np.float32)


def zscore_cols(X: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    X = np.asarray(X, np.float64)
    return ((X - X.mean(0)) / np.maximum(X.std(0), eps)).astype(np.float32)


def row_norm(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, np.float64)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return (X / np.maximum(n, 1e-8)).astype(np.float32)


def rz(L: np.ndarray) -> np.ndarray:
    L = np.asarray(L, np.float64)
    return ((L - L.mean(1, keepdims=True)) / np.maximum(L.std(1, keepdims=True), 1e-6)).astype(np.float32)


def cosine_logits(Q: np.ndarray, G: np.ndarray) -> np.ndarray:
    return (row_norm(Q) @ row_norm(G).T).astype(np.float32)


def weighted_ridge(X: np.ndarray, Y: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    """W (F,D) solving min ||√w (X W - Y)|| + λ||W||; no intercept."""
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64)
    w = np.asarray(w, np.float64).ravel()
    assert X.shape[0] == Y.shape[0] == w.shape[0]
    sw = np.sqrt(np.maximum(w, 0.0))
    Xw = X * sw[:, None]
    Yw = Y * sw[:, None]
    F = X.shape[1]
    A = Xw.T @ Xw + float(lam) * np.eye(F)
    B = Xw.T @ Yw
    W = np.linalg.solve(A, B)
    return W.astype(np.float64)


def anscombe_4win(raw: np.ndarray) -> np.ndarray:
    """raw (G,R,U,25) → (G,R,U,4) exp74/exp32 windows [(3,7),(7,11),(11,16),(16,23)]."""
    wins = [(3, 7), (7, 11), (11, 16), (16, 23)]
    out = [raw[..., a:b].sum(-1) for a, b in wins]
    return np.sqrt(np.stack(out, -1) + 0.375).astype(np.float32)


def soft_align_score(
    X: np.ndarray,
    Z: np.ndarray,
    P: np.ndarray,
    *,
    lam: float,
    p_conf: float,
    X_fit: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One EM step: soft targets Y=P@Z, fit W on X_fit (or X), score cosine(X@W, Z).

    Row-equivariant in (X, P): permuting query rows of X and P together
    permutes output logits identically (Z gallery fixed).
    """
    X = np.asarray(X, np.float64)
    Z = np.asarray(Z, np.float64)
    P = np.asarray(P, np.float64)
    assert X.shape[0] == P.shape[0] == Z.shape[0]
    assert P.shape[1] == Z.shape[0]
    w = np.power(np.maximum(P.max(1), 0.0), float(p_conf))
    w = w / (w.mean() + 1e-12)
    Y = P @ Z
    Xw = X if X_fit is None else np.asarray(X_fit, np.float64)
    assert Xw.shape == X.shape
    W = weighted_ridge(Xw, Y, w, lam)
    L = cosine_logits(X @ W, Z)
    return L.astype(np.float32), W.astype(np.float32)


def align_step(
    X: np.ndarray,
    Z: np.ndarray,
    P: np.ndarray,
    *,
    lam: float,
    p_conf: float,
    X_fit: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unsupervised soft-target step → (L_align, W, Y)."""
    L, W = soft_align_score(X, Z, P, lam=lam, p_conf=p_conf, X_fit=X_fit)
    Y = (np.asarray(P, np.float64) @ np.asarray(Z, np.float64)).astype(np.float32)
    return L, W, Y


def align_and_score(X: np.ndarray, P: np.ndarray, Z: np.ndarray, *, lam: float = 100.0, p_conf: float = 0.5) -> np.ndarray:
    """Row-equivariant align+score used by the permutation gate."""
    L, _ = soft_align_score(X, Z, P, lam=lam, p_conf=p_conf, X_fit=X)
    return L
