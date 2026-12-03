"""T2 nested γ/τ + pooled outlier-day weights + Huber trial pooling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from scripts.exp32_gaussian import add_evidence
from scripts.exp50_temporal_filters import time_bank, time_components, project
from siclink.exp95_s1.hooks import S1Hooks, build_locked_logits_s1, score_time_gamma, unit_w_dead, split_half_reliability
from siclink.exp95a_core.locked import corrected_counts, hooked_view, _within_cov


@dataclass
class T2Hooks(S1Hooks):
    p_day: float = 0.0  # 0 → uniform; else w_s = clip(cos,0,1)^p_day
    huber_sigma: float = 0.0  # 0 → plain mean; else soft Huber at 2.5σ
    day_w: Optional[np.ndarray] = None


def rate_profile(raw: np.ndarray) -> np.ndarray:
    return raw.mean((0, 1)).ravel()


def day_weights_from_target(train_raws: list, target_raw: np.ndarray, p_day: float) -> np.ndarray:
    pt = rate_profile(target_raw)
    sims = []
    for x in train_raws:
        ps = rate_profile(x)
        a, b = pt - pt.mean(), ps - ps.mean()
        sims.append(float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)))
    w = np.clip(np.asarray(sims, float), 0.0, 1.0)
    if p_day <= 0:
        return np.ones(len(w)) / len(w)
    w = w ** p_day
    return w / max(w.sum(), 1e-12)


def huber_pool_repeats(x: np.ndarray, sigma_k: float = 2.5) -> np.ndarray:
    """x (G,R,...) → robust mean over axis=1."""
    if sigma_k <= 0:
        return x.mean(1)
    med = np.median(x, axis=1, keepdims=True)
    resid = x - med
    # per-feature σ from MAD
    mad = np.median(np.abs(resid), axis=1, keepdims=True) + 1e-6
    sigma = 1.4826 * mad
    clipped = np.clip(resid, -sigma_k * sigma, sigma_k * sigma)
    return (med + clipped).mean(1)


def weighted_pool_fit(fit: list, days: list, w: np.ndarray):
    """Replicate days with multiplicity ≈ weights for hooked path that averages equally.

    Instead return soft-weighted means by expanding list with copies (integer approx)
    OR inject into custom builder. Here: return w for score_time_gamma day mix.
    """
    return w / w.sum()


def build_locked_logits_t2(fit, days, q, y, kernel, hooks: T2Hooks):
    """Like build_locked_logits_s1 but with optional day weights + Huber on query."""
    hooks.mark_transductive()
    if hooks.huber_sigma > 0:
        # Huberize query repeats before corrected_counts / time
        # q is (G,R,D) counts; y is time-bank (G,R,U,K)
        q = q.copy()
        # apply on last dims via reshape
        qm = huber_pool_repeats(q, 2.5)
        # broadcast back as single-repeat then tile — simpler: replace each repeat with robust mean
        q = np.repeat(qm[:, None], q.shape[1], axis=1)
    locked_q = corrected_counts(fit, q, "locked")
    z_q = 2 * np.sqrt(locked_q + 0.375)
    tw = _within_cov(z_q) if hooks.beta_target_within > 0 else None
    # day-weighted view: temporarily reweight by repeating soft — use hooked_view stock then
    # re-score time with day weights via score_time_gamma after scaling days
    if hooks.day_w is not None and hooks.p_day > 0:
        w = hooks.day_w / hooks.day_w.sum()
        # soft: scale each day's contribution by constructing weighted mean templates
        # Approximate: multiply each fit day by sqrt(w) in residual space — use expanded list
        fit_w, days_w = [], []
        for wi, f, d in zip(w, fit, days):
            n = max(1, int(round(wi * 10)))
            fit_w.extend([f] * n)
            days_w.extend([d] * n)
        fit_use, days_use = fit_w, days_w
    else:
        fit_use, days_use = fit, days
    l_view = hooked_view(fit_use, locked_q, kernel, None, hooks, target_within=tw)[2]
    filters = time_components(days_use, "t2")
    tw_p = _within_cov(project(y, filters)) if hooks.beta_target_within > 0 else None
    l_time = score_time_gamma(days_use, filters, y, kernel, None, hooks, target_within_proj=tw_p)
    return add_evidence(l_view, l_time, 0.75).astype(np.float32)
