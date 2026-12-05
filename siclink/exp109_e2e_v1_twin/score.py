"""Standalone Σ⁻¹ scorer over predicted neural templates (zero KRR blend)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve


def fit_cov_from_Y(Y_reps: np.ndarray) -> dict:
    """Y_reps (G,R,D) standardized neural features → cov over D."""
    G, R, D = Y_reps.shape
    m = Y_reps.mean(1)
    e = (Y_reps - m[:, None]).reshape(-1, D)
    cov = e.T @ e / (G * (R - 1))
    cov = 0.6 * cov + 0.4 * np.diag(np.maximum(np.diag(cov), 0.1)) + 0.03 * np.eye(D)
    return dict(cov=cov, fit_repeats=R)


def score_precision_Y(
    query: np.ndarray,
    templates: np.ndarray,
    cov: np.ndarray,
    center: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> np.ndarray:
    """
    query (G,D), templates (G,D) — both in same neural space.
    Frozen center/scale → exact row-permutation equivariance.
    Returns logits (G,G).
    """
    if center is None:
        center = query.mean(0)
    if scale is None:
        scale = np.maximum((query - center).std(0), 0.08)
    q = (query - center) / scale
    t = (templates - center) / scale
    transform = solve(cov, t.T, assume_a="pos")
    return q @ transform


def hybrid_from_L(L, ids_sub, util, S, tau=0.17):
    from scripts.exp32_expected_ocf import posterior

    P = posterior(np.asarray(L, np.float32), float(tau))
    # util/S indexed by global glyph ids
    pred_local = (P @ util[np.ix_(ids_sub, ids_sub)].T).argmax(1)
    # Prefer S lookup on global ids
    pred_ids = ids_sub[pred_local]
    return float(S[pred_ids, ids_sub].mean()), pred_local
