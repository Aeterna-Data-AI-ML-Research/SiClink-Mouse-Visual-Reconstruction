"""EXP100 scoring: per-(unit,bin) z-score + dead_p reliability inside Mahalanobis (TRANSDUCTIVE)."""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve, pinvh

from siclink.exp99_gm.score import within_cov, poisson_ll, std_match, flatten_ut, anscombe_windows


def unit_bin_zscore(X):
    """X (G,D) → per-column z across glyphs (TRANSDUCTIVE target-block)."""
    mu = X.mean(0, keepdims=True)
    sd = np.maximum(X.std(0, keepdims=True), 1e-4)
    return ((X - mu) / sd).astype(np.float32), mu, sd


def dead_weights_from_raw(raw_GRUT, p=0.25):
    """split-half reliability ** p from (G,R,U,Tbins). Returns (U,) weights."""
    X = anscombe_windows(raw_GRUT)  # G,R,U,8
    even = X[:, 0::2].mean(1)
    odd = X[:, 1::2].mean(1)
    rel = []
    for u in range(X.shape[2]):
        a = even[:, u].ravel()
        b = odd[:, u].ravel()
        a = a - a.mean()
        b = b - b.mean()
        r = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        rel.append(max(r, 0.0))
    rel = np.asarray(rel, np.float64)
    w = np.maximum(rel, 0.0) ** p
    w = w / (w.mean() + 1e-8)
    return w.astype(np.float32)


def mahalanobis_ll_weighted(query, templates, cov, w_unit_temp=None):
    """query/templates (G,D); optional D-weights; ridge + pinv fallback."""
    q = np.asarray(query, np.float64)
    t = np.asarray(templates, np.float64)
    cov = np.asarray(cov, np.float64)
    D = cov.shape[0]
    # strong diagonal ridge
    cov = cov + (0.08 * np.trace(cov) / D + 0.05) * np.eye(D)
    if w_unit_temp is not None:
        w = np.asarray(w_unit_temp, np.float64).ravel()
        assert w.shape[0] == q.shape[1]
        sw = np.sqrt(np.maximum(w, 1e-3))
        q = q * sw[None]
        t = t * sw[None]
        cov = (sw[:, None] * cov) * sw[None, :]
        cov = cov + 0.05 * np.eye(D)
    try:
        Prec_T = solve(cov, t.T, assume_a="pos", check_finite=False)
    except Exception:
        Prec_T = pinvh(cov) @ t.T
    return (q @ Prec_T - 0.5 * np.sum(t.T * Prec_T, axis=0)).astype(np.float32)


def score_mahal_v2(q_GUT, mu_GUT, raw_for_cov_GRUT, use_zscore=True, dead_p=0.25):
    """Build L_m with optional per-(unit,bin) z-score + dead weights. TRANSDUCTIVE."""
    qf = flatten_ut(q_GUT)
    tf = flatten_ut(mu_GUT)
    tag = "TRANSDUCTIVE"
    # cov from within-repeat residuals of anscombe windows
    Xw = anscombe_windows(raw_for_cov_GRUT)  # G,R,U,8
    G, R, U, T = Xw.shape
    flat = Xw.reshape(G, R, -1)
    if use_zscore:
        # z-score each feature across glyphs using mean over reps first
        mu_g = flat.mean(1)  # G,D
        mu_g_z, m, s = unit_bin_zscore(mu_g)
        # apply same m,s to residuals for cov
        flat_z = (flat - m[:, None, :]) / s[:, None, :]
        cov = within_cov(flat_z.astype(np.float64), shrink=0.45, eps=0.08)
        qf = ((qf - m.ravel()) / s.ravel()).astype(np.float32)
        tf = ((tf - m.ravel()) / s.ravel()).astype(np.float32)
    else:
        cov = within_cov(flat.astype(np.float64), shrink=0.35, eps=0.05)
    w = None
    if dead_p and dead_p > 0:
        wu = dead_weights_from_raw(raw_for_cov_GRUT, p=dead_p)
        w = np.repeat(wu, T)
    L = mahalanobis_ll_weighted(qf, tf, cov, w)
    return L, tag
