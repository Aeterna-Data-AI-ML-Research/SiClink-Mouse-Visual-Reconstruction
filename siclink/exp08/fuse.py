"""exp08 fuse helpers: column-centered FWD logits + CSLS hub margin (inductive)."""
from __future__ import annotations

import numpy as np

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def col_center_l2(X: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Column-standardize then L2-normalize rows. X (N, D) or (C, ...)."""
    X = np.asarray(X, np.float32)
    flat = X.reshape(len(X), -1)
    mu = flat.mean(0, keepdims=True)
    sd = flat.std(0, keepdims=True) + eps
    z = (flat - mu) / sd
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-8
    return z.astype(np.float32)


def logits_fwd_centered(
    Q: np.ndarray,
    P_bank: np.ndarray,
    *,
    stability: np.ndarray | None = None,
    hub_means: np.ndarray | None = None,
    beta: float = 0.25,
) -> np.ndarray:
    """Cosine logits after column-centering both query and bank (anti-hub).

    Optionally subtract β * hub_means[c] (train-fitted CSLS margin).
    """
    if stability is not None:
        w = stability[None, ...]
        Q = Q * w
        P_bank = P_bank * w
    q = col_center_l2(Q)
    p = col_center_l2(P_bank)
    Z = (q @ p.T).astype(np.float32)
    if hub_means is not None and beta > 0:
        Z = Z - float(beta) * np.asarray(hub_means, np.float32)[None, :]
    return Z


def fit_fwd_hub(Q_train: np.ndarray, P_bank: np.ndarray, stability=None) -> np.ndarray:
    """Train hub = mean cosine of train queries vs each bank column (after centering)."""
    Z = logits_fwd_centered(Q_train, P_bank, stability=stability, hub_means=None, beta=0.0)
    return Z.mean(0).astype(np.float32)


def dpca_project(Zw: np.ndarray, y: np.ndarray, k: int = 4) -> tuple[np.ndarray, np.ndarray | None]:
    """Project out top-k within-glyph residual PCs. Returns (Zw_proj, P) with P (D,k)."""
    if k <= 0:
        return Zw, None
    resid = []
    for c in np.unique(y):
        m = y == c
        if m.sum() < 2:
            continue
        resid.append(Zw[m] - Zw[m].mean(0))
    if not resid:
        return Zw, None
    R = np.concatenate(resid, 0)
    _, _, Vt = np.linalg.svd(R.astype(np.float64), full_matrices=False)
    P = Vt[:k].T  # D,k
    out = Zw - (Zw @ P) @ P.T
    return out.astype(np.float32), P.astype(np.float32)


def apply_dpca(Zw: np.ndarray, P: np.ndarray | None) -> np.ndarray:
    if P is None:
        return Zw
    return (Zw - (Zw @ P) @ P.T).astype(np.float32)
