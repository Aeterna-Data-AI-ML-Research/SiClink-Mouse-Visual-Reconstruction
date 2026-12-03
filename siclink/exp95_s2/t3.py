"""Task-3 closed-form levers: task1 cov pool, EB session shrink, pre-Sinkhorn fusion."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import solve
from scipy.special import softmax

from scripts.exp32_gaussian import add_evidence, signed_templates
from scripts.exp32_expected_ocf import posterior
from scripts.exp50_temporal_filters import project, time_bank, time_components
from siclink.exp28_krr_assign.features import krr, reliability
from siclink.exp95a_core.locked import CovHooks, HookedGaussianEncoder, _within_cov, hooked_view, hooked_score_time
from scripts.exp32_day_mixture import evidence
from scripts.run_exp29_gain39_timing import gain_ll


@dataclass
class T3Hooks(CovHooks):
    """T3-specific: task1 extra cov, per-unit α_u session mix, γ_krr."""

    gamma_krr: float = 0.75
    kappa_eb: float = 0.0  # 0 → fixed 0.5 session mix (anchor)
    alpha_fixed: float = 0.5  # anchor when kappa_eb==0
    unit_r_cross: Optional[np.ndarray] = None  # (U,) for EB
    day_weights: Optional[np.ndarray] = None  # for outlier-day (shared with T2)
    tag: str = "INDUCTIVE"


def task1_within_cov(raw_task1: np.ndarray, profile: Optional[np.ndarray] = None) -> np.ndarray:
    """Within-stimulus residual cov from test/task1 same-session (G,20,U,T).

    If profile is given, run time_bank so features match HookedGaussianEncoder Anscombe space.
    Else fall back to 4-window unit features (may not match view dim — caller must check).
    """
    if profile is not None:
        q, _ = time_bank(raw_task1, profile)
        z = 2 * np.sqrt(q + 0.375)
        return _within_cov(z)
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw_task1[..., a:b].sum(-1) for a, b in windows], -1)
    z = 2 * np.sqrt(counts.reshape(*counts.shape[:2], -1) + 0.375)
    return _within_cov(z)


def unit_r_cross_from_days(fit: list[np.ndarray]) -> np.ndarray:
    """Per-unit cross-day stability on mean rates. fit list of (G,R,U,T) or (G,R,D)."""
    means = []
    for x in fit:
        if x.ndim == 4:
            m = x.mean((1, 3))  # (G,U)
        else:
            m = x.mean(1)
            # if D = U*something, take first U dims approx — prefer 4D
        means.append(m)
    U = means[0].shape[1]
    rs = []
    for a in range(len(means)):
        for b in range(a + 1, len(means)):
            r = np.zeros(U)
            for u in range(U):
                xa, xb = means[a][:, u], means[b][:, u]
                if xa.std() < 1e-8 or xb.std() < 1e-8:
                    r[u] = 0.0
                else:
                    r[u] = float(np.corrcoef(xa, xb)[0, 1])
            rs.append(np.nan_to_num(r, nan=0.0))
    return np.mean(rs, 0)


def alpha_u(r_cross: np.ndarray, kappa: float) -> np.ndarray:
    """α_u = clip(r/(r+κ), 0.1, 0.85); κ=0 → constant 0.5 anchor."""
    if kappa <= 0:
        return np.full_like(r_cross, 0.5, dtype=np.float64)
    a = r_cross / (r_cross + kappa)
    return np.clip(a, 0.10, 0.85)


def score_time_t3(days, filt, query, kernel, session, hooks: T3Hooks, target_within_proj=None):
    xs = [project(x, filt) for x in days]
    obs = project(query, filt)
    means, cov = [], []
    for x in xs:
        m = x.mean(1)
        means.append(m - m.mean(0))
        e = (x - m[:, None]).reshape(-1, m.shape[1])
        cov.append(e.T @ e / (len(m) * (x.shape[1] - 1)))
    S = len(xs)
    if hooks.day_weights is not None:
        weights = np.asarray(hooks.day_weights, float)
        weights = weights / weights.sum()
    else:
        weights = np.ones(S) / S
    if session is not None:
        # EB per-unit: blend session vs all — applied after pooled mean via α
        if hooks.kappa_eb > 0 and hooks.unit_r_cross is not None:
            # projected dim = U * n_comp; broadcast α per unit across comps
            # fallback: scalar mean α
            a = float(alpha_u(hooks.unit_r_cross, hooks.kappa_eb).mean())
        else:
            a = hooks.alpha_fixed
        weights = weights * (1 - a)
        weights[session] += a
        weights = weights / weights.sum()
    m = np.tensordot(weights, np.array(means), 1)
    c = np.tensordot(weights, np.array(cov), 1)
    if target_within_proj is not None and hooks.beta_target_within > 0:
        c = (1 - hooks.beta_target_within) * c + hooks.beta_target_within * target_within_proj
        hooks.tag = "TRANSDUCTIVE"
    if hooks.extra_within_cov is not None and hooks.extra_within_weight > 0:
        # extra_within may be wrong dim — only apply if matching
        if hooks.extra_within_cov.shape == c.shape:
            w = hooks.extra_within_weight
            c = (1 - w) * c + w * hooks.extra_within_cov
            hooks.tag = "TRANSDUCTIVE"
    g = float(hooks.gamma_krr)
    mean = g * signed_templates(m, kernel)[0] + (1 - g) * m
    x = obs.mean(1)
    x = x - (x.mean(0) if session is None else xs[session].mean((0, 1)))
    sh = hooks.shrink_diag
    c = (1 - sh) * c + sh * np.diag(c.diagonal()) + max(0.025, 0.2 * np.median(c.diagonal())) * np.eye(len(c))
    return x @ solve(c, mean.T, assume_a="pos")


def build_t3_base_logits(fit, days, q, y, kernel, session: int, hooks: T3Hooks):
    """L_base = view + score_time @ 0.35 (exp69 episodes recipe) for one session."""
    hooks.mark_transductive()
    # view with session index
    l_view = hooked_view(fit, q, kernel, session, hooks)[2]
    filters = time_components(days, "t3")
    tw_p = _within_cov(project(y, filters)) if hooks.beta_target_within > 0 else None
    # inject task1 cov into score_time if dims match projected space — else only view path
    l_time = score_time_t3(days, filters, y, kernel, session, hooks, target_within_proj=tw_p)
    return add_evidence(l_view, l_time, 0.35).astype(np.float32)


def neural_other_logits(train, trial, features_fn):
    """Closed-form neural cosine gallery (exp69 episodes template path) as L_other proxy.

    This is the gallery branch without the deep Retriever — used when nets not yet cached;
    when Retriever available prefer that.
    """
    features = [features_fn(x) for x in train]
    means = [x.mean((0, 1)) for x in features]
    scales = [np.maximum(0.12, x.std((0, 1))) for x in features]
    templates = [(x.mean(1) - m) / s for x, m, s in zip(features, means, scales)]
    shared = np.mean(templates, 0)
    j = 0  # single-session query path uses matching session templates in episodes
    # For multi-session train list, episodes iterates per session; here caller passes one session
    obs = (features_fn(trial)[:, 0] - means[0]) / scales[0]
    g = 0.5 * templates[0] + 0.5 * shared

    def norm(x):
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)

    return (norm(obs) @ norm(g).T).astype(np.float32)


def fuse_pre_sinkhorn(L_base: np.ndarray, L_other: np.ndarray, w: float, tau: float) -> np.ndarray:
    """Log-space fuse then Sinkhorn-ish row posterior at temperature τ."""
    # center channels
    def ctr(X):
        return X - X.mean(1, keepdims=True)

    fused = ctr(L_base) + w * ctr(L_other)
    return posterior(fused.astype(np.float32), tau)


def decode_util(P: np.ndarray, ids: np.ndarray, util: np.ndarray) -> np.ndarray:
    return ids[(P @ util.T).argmax(1)]
