"""Row-z + Sinkhorn scoring (permutation-equivariant). No BatchNorm."""
from __future__ import annotations

import numpy as np
import torch


def row_z(L: np.ndarray) -> np.ndarray:
    L = np.asarray(L, np.float64)
    return ((L - L.mean(1, keepdims=True)) / np.maximum(L.std(1, keepdims=True), 1e-6)).astype(np.float32)


def sinkhorn_posterior(L: np.ndarray, tau: float, n_iters: int = 40) -> np.ndarray:
    """Row/col-centered Sinkhorn posterior; supports rectangular (N_q × N_g) Task3 logits.

    Row-permutation equivariant: P(L[perm]) == P(L)[perm].
    """
    x = np.asarray(L, np.float64)
    assert x.ndim == 2
    n_q, n_g = x.shape
    x = x - x.mean(1, keepdims=True)
    x = x - x.mean(0, keepdims=True)
    scale = max(float(np.median(x.std(1))) * float(tau), 1e-5)
    kernel = np.exp(np.clip((x - x.max(1, keepdims=True)) / scale, -60, 0))
    v = np.ones(n_g, np.float64)
    for _ in range(n_iters):
        u = 1.0 / np.maximum(kernel @ v, 1e-30)  # n_q
        v = 1.0 / np.maximum(kernel.T @ u, 1e-30)  # n_g
        v /= max(v.mean(), 1e-30)
    p = kernel * v[None, :]
    p /= np.maximum(p.sum(1, keepdims=True), 1e-30)
    return p.astype(np.float32)


def score_fn_numpy(X: np.ndarray, sess: np.ndarray, model, device) -> np.ndarray:
    """Raw cosine logits L (N,2408). Row-equivariant in X rows."""
    model.eval()
    outs = []
    bs = 512
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i : i + bs]).to(device)
            sb = torch.from_numpy(sess[i : i + bs]).to(device)
            outs.append(model(xb, sb).float().cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def post_fn_numpy(X: np.ndarray, sess: np.ndarray, model, device, tau: float) -> np.ndarray:
    L = score_fn_numpy(X, sess, model, device)
    return sinkhorn_posterior(row_z(L), tau)


def top1_r100(L: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-L, 1)
    top1 = float((order[:, 0] == y).mean())
    r100 = float((order[:, :100] == y[:, None]).any(1).mean())
    return top1, r100


def hybrid_from_posterior(P: np.ndarray, y_local: np.ndarray, ids: np.ndarray, util: np.ndarray, S: np.ndarray) -> float:
    pred_local = (P @ util.T).argmax(1)
    pred = ids[pred_local]
    gt = ids[y_local]
    return float(S[pred, gt].mean())


def hybrid_from_logits(L: np.ndarray, y_local: np.ndarray, ids: np.ndarray, util: np.ndarray, S: np.ndarray, tau: float) -> float:
    P = sinkhorn_posterior(row_z(L), tau)
    return hybrid_from_posterior(P, y_local, ids, util, S)


def make_q_top24(S_sub: np.ndarray, temp: float = 5.0) -> np.ndarray:
    """S_sub (2408,2408) → soft targets Q (2408,2408) with mass on {y}∪Top24."""
    G = S_sub.shape[0]
    Q = np.zeros((G, G), np.float32)
    for i in range(G):
        row = S_sub[i].astype(np.float64)
        idx = np.argpartition(-row, 24)[:24]
        if i not in idx:
            idx = np.concatenate([idx[:23], [i]])
        logits = row[idx] / temp
        e = np.exp(logits - logits.max())
        e /= e.sum()
        Q[i, idx] = e.astype(np.float32)
    return Q
