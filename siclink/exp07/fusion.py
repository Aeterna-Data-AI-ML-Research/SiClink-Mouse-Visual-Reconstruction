"""Engine 4: calibrated fusion + inductive CSLS-MBR vs transductive Sinkhorn-MBR."""
from __future__ import annotations

import numpy as np

from siclink.ocf_approx import mbr_select
from siclink.ocf_bank import csls_debias, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def fuse_logits(parts: list[np.ndarray], w: np.ndarray | None = None) -> np.ndarray:
    zs = [row_zscore(p.astype(np.float32)) for p in parts]
    if w is None:
        w = np.ones(len(zs), np.float32) / len(zs)
    w = np.asarray(w, np.float32)
    w = w / w.sum()
    out = np.zeros_like(zs[0])
    for a, z in zip(w, zs):
        out += a * z
    return out


def inductive_decode(
    logits: np.ndarray,
    S_ocf: np.ndarray,
    *,
    beta: float = 0.35,
    tau: float = 1.0,
    top_m: int = 32,
    class_ids: np.ndarray | None = None,
) -> np.ndarray:
    """CSLS hubness debias → softmax → hybrid Exact-OCF MBR.

    Returns glyph ids when ``class_ids`` is provided; else column indices.
    """
    hub = logits.mean(0)
    Zi = row_zscore(csls_debias(logits, beta=beta, hub_means=hub))
    if class_ids is None:
        return mbr_select(Zi, S_ocf, tau=tau, top_m=top_m)
    class_ids = np.asarray(class_ids, np.int64)
    return mbr_select(Zi, S_ocf, gallery_ids=class_ids, tau=tau, top_m=top_m)


def sinkhorn_knopp(log_p: np.ndarray, *, eps: float = 0.05, n_iter: int = 60) -> np.ndarray:
    """Entropic Sinkhorn → doubly-stochastic posterior (N,C)."""
    P = np.exp(log_p / max(eps, 1e-4))
    P = P / P.sum() * min(P.shape)
    for _ in range(n_iter):
        P = P / P.sum(1, keepdims=True).clip(1e-12)
        P = P / P.sum(0, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def transductive_decode(
    logits: np.ndarray,
    S_ocf: np.ndarray,
    *,
    eps: float = 0.05,
    tau: float = 1.0,
    top_m: int = 32,
    class_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Sinkhorn doubly-stochastic posterior → hybrid OCF MBR. Returns glyph ids when class_ids set."""
    Zi = row_zscore(logits.astype(np.float32)) / max(tau, 1e-3)
    if Zi.shape[0] == Zi.shape[1]:
        post = sinkhorn_knopp(Zi, eps=eps)
        Zi = np.log(post.clip(1e-12))
    if class_ids is None:
        return mbr_select(Zi, S_ocf, tau=1.0, top_m=top_m)
    class_ids = np.asarray(class_ids, np.int64)
    return mbr_select(Zi, S_ocf, gallery_ids=class_ids, tau=1.0, top_m=top_m)


def fit_simplex_oof(stack: np.ndarray, y: np.ndarray, n_steps: int = 150) -> np.ndarray:
    """stack (N,M,C) → simplex w."""
    n, m, c = stack.shape
    w = np.ones(m, np.float64) / m
    y = y.astype(np.int64)
    for _ in range(n_steps):
        Z = np.tensordot(w, stack, axes=(0, 1))
        Z = Z - Z.max(1, keepdims=True)
        p = np.exp(Z)
        p /= p.sum(1, keepdims=True)
        g = np.zeros(m)
        for k in range(m):
            Lk = stack[:, k]
            g[k] = -np.mean(Lk[np.arange(n), y] - (p * Lk).sum(1))
        w = np.clip(w - 0.2 * g, 1e-6, None)
        w /= w.sum()
    return w.astype(np.float32)
