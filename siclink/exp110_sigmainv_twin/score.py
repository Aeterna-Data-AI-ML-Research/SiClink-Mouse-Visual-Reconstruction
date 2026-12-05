"""Fair row_z → Sinkhorn(τ_z) evaluator (scale-normalized)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve

from scripts.exp32_expected_ocf import posterior


def row_z(L: np.ndarray) -> np.ndarray:
    L = np.asarray(L, np.float64)
    return (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-8)


def med_row_std(L: np.ndarray) -> float:
    return float(np.median(np.std(np.asarray(L, np.float64), axis=1)))


def score_precision_Y(query, templates, cov, center=None, scale=None):
    if center is None:
        center = query.mean(0)
    if scale is None:
        scale = np.maximum((query - center).std(0), 0.08)
    q = (query - center) / scale
    t = (templates - center) / scale
    return q @ solve(cov, t.T, assume_a="pos")


def hybrid_rowz(L, local_idx, ids_all, util, S, tau_z: float):
    """row_z(L) then Sinkhorn via posterior; with row_z, med_row_std≈1 so τ≈τ_z."""
    Lz = row_z(L)
    P = posterior(np.asarray(Lz, np.float32), float(tau_z))
    u = util[np.ix_(local_idx, local_idx)]
    pred_sub = (P @ u.T).argmax(1)
    pred_ids = ids_all[local_idx[pred_sub]]
    true_ids = ids_all[local_idx]
    return float(S[pred_ids, true_ids].mean()), pred_sub


def topk_metrics(L, yloc):
    order = np.argsort(-np.asarray(L), 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R5_pct": float((order[:, :5] == yloc[:, None]).any(1).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
    }
