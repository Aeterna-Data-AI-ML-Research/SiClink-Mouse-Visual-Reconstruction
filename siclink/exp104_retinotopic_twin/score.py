"""Standalone Σ^{-1} scorer — twin templates replace KRR completely (zero KRR blend)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve


def fit_cov_weights(fit_anscombe: list[np.ndarray], twin_templates: np.ndarray | None = None):
    """
    fit_anscombe: list of (G,R,D) Anscombe-transformed train days (same as GaussianEncoder.train).
    Returns cov (D,D), scales, center stats for session=None scoring.
    """
    standard = []
    covs = []
    gains = []
    scales = []
    for s in fit_anscombe:
        g = s.mean((0, 1))
        d = np.maximum(s.mean(1).std(0), 0.08)
        gains.append(g)
        scales.append(d)
        z = (s - g) / d
        standard.append(z)
        res = (z - z.mean(1, keepdims=True)).reshape(-1, z.shape[-1])
        covs.append(res.T @ res / (len(z) * (z.shape[1] - 1)))
    pooled = np.mean([x.mean(1) for x in standard], 0)
    cov = np.mean(covs, 0)
    cov = 0.6 * cov + 0.4 * np.diag(np.maximum(np.diag(cov), 0.1)) + 0.03 * np.eye(len(cov))
    return dict(cov=cov, pooled=pooled, gains=gains, scales=scales, fit_repeats=fit_anscombe[0].shape[1])


def score_precision(query_counts: np.ndarray, templates: np.ndarray, cov: np.ndarray, fit_repeats: int, weight=None):
    """
    query_counts: (G,R,D) raw counts (pre-Anscombe) OR already Anscombe — we apply Anscombe here.
    templates: (G,D) predicted twin means in Anscombe/standardized feature space matching encoder.
    Returns logits (G,G) where columns index template glyphs (same order as templates rows).
    Row-permutation equivariant: score(q[perm]) == score(q)[perm].
    """
    raw = 2 * np.sqrt(query_counts + 0.375)
    center = raw.mean((0, 1))
    data = raw.mean(1)
    observed_var = data.var(0)
    noise = raw.var(1, ddof=1).mean(0) if raw.shape[1] > 1 else np.zeros_like(observed_var)
    scale = np.sqrt(np.maximum(observed_var + noise * (1 / fit_repeats - 1 / raw.shape[1]), 0.08**2))
    query = (data - center) / scale
    # templates assumed already in comparable z-space; re-center/scale like query features
    # Use templates as absolute Anscombe means → standardize with same center/scale
    tmpl = (templates - center) / scale
    if weight is None:
        weight = np.ones(query.shape[1], np.float64)
    w = np.sqrt(weight)
    transform = solve(cov, (tmpl * w).T, assume_a="pos")
    return (query * w) @ transform


def score_mix(query_counts, twin_tmpl, emp_tmpl, cov, fit_repeats, gamma_twin=1.0):
    """γ=1 pure twin; γ=0.96 twin + 0.04 emp (ZERO KRR)."""
    tmpl = float(gamma_twin) * twin_tmpl + (1.0 - float(gamma_twin)) * emp_tmpl
    return score_precision(query_counts, tmpl, cov, fit_repeats)
