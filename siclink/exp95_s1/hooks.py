"""Covariance / day-mix / γ_krr hooks extending exp95a_core.locked."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.linalg import solve

from scripts.exp32_gaussian import signed_templates, add_evidence
from scripts.exp50_temporal_filters import time_components, project
from siclink.exp28_krr_assign.features import krr, reliability
from siclink.exp95a_core.locked import (
    CovHooks,
    corrected_counts,
    hooked_evidence,
    hooked_view,
    hooked_score_time,
    _within_cov,
    refuse_with_new_locked,
    gain_ll,
)


@dataclass
class S1Hooks(CovHooks):
    """Sprint-1 hooks: L1b β_t, γ_krr override, shrink, per-day mix flags."""

    gamma_krr: float = 0.75  # score_time / view template blend
    # when True, score each source day alone (L1_b)
    per_day_mix: bool = False
    day_mix_mode: str = "profile"  # profile | sharpness
    T_day: float = 0.05
    lambda_mix: float = 1.0  # 1=replace pooled; 0=pooled only


def score_time_gamma(days, filt, query, kernel, session, hooks: S1Hooks, target_within_proj=None):
    """score_time with injectable γ_krr and optional target-within / drift."""
    xs = [project(x, filt) for x in days]
    obs = project(query, filt)
    means, cov = [], []
    for x in xs:
        m = x.mean(1)
        means.append(m - m.mean(0))
        e = (x - m[:, None]).reshape(-1, m.shape[1])
        cov.append(e.T @ e / (len(m) * (x.shape[1] - 1)))
    weights = np.ones(len(xs)) / len(xs)
    if session is not None:
        weights *= 0.5
        weights[session] += 0.5
    m = np.tensordot(weights, np.array(means), 1)
    c = np.tensordot(weights, np.array(cov), 1)
    if hooks.beta_drift > 0:
        M = np.stack(means, 0)
        bar = M.mean(0)
        d = (M - bar[None]).reshape(-1, M.shape[-1])
        c = c + hooks.beta_drift * (d.T @ d / max(len(d) - 1, 1))
    if target_within_proj is not None and hooks.beta_target_within > 0:
        c = (1 - hooks.beta_target_within) * c + hooks.beta_target_within * target_within_proj
        hooks.tag = "TRANSDUCTIVE"
    g = float(hooks.gamma_krr)
    mean = g * signed_templates(m, kernel)[0] + (1 - g) * m
    x = obs.mean(1)
    x = x - (x.mean(0) if session is None else xs[session].mean((0, 1)))
    sh = hooks.shrink_diag
    c = (1 - sh) * c + sh * np.diag(c.diagonal()) + max(0.025, 0.2 * np.median(c.diagonal())) * np.eye(
        len(c)
    )
    return x @ solve(c, mean.T, assume_a="pos")


def build_locked_logits_s1(fit, days, q, y, kernel, hooks: Optional[S1Hooks] = None):
    hooks = hooks or S1Hooks()
    hooks.mark_transductive()
    locked_q = corrected_counts(fit, q, "locked")
    z_q = 2 * np.sqrt(locked_q + 0.375)
    tw = _within_cov(z_q) if hooks.beta_target_within > 0 else None
    # view path: use hooked_view (γ_krr mainly for score_time; view keeps stock KRR mix)
    l_view = hooked_view(fit, locked_q, kernel, None, hooks, target_within=tw)[2]
    filters = time_components(days, "t2")
    tw_p = _within_cov(project(y, filters)) if hooks.beta_target_within > 0 else None
    l_time = score_time_gamma(days, filters, y, kernel, None, hooks, target_within_proj=tw_p)
    return add_evidence(l_view, l_time, 0.75).astype(np.float32)


def build_per_day_logits(fit, days, q, y, kernel, hooks: S1Hooks):
    """Score each source day independently then mix (L1_b). TRANSDUCTIVE weights."""
    hooks.mark_transductive()
    locked_q = corrected_counts(fit, q, "locked")
    z_q = 2 * np.sqrt(locked_q + 0.375)
    tw = _within_cov(z_q) if hooks.beta_target_within > 0 else None
    filters = time_components(days, "t2")
    tw_p = _within_cov(project(y, filters)) if hooks.beta_target_within > 0 else None
    day_logits = []
    for s in range(len(fit)):
        # single-day fit/days for templates; cov still blended with target within
        l_view = hooked_view([fit[s]], locked_q, kernel, 0, hooks, target_within=tw)[2]
        l_time = score_time_gamma([days[s]], filters, y, kernel, 0, hooks, target_within_proj=tw_p)
        day_logits.append(add_evidence(l_view, l_time, 0.75).astype(np.float32))
    day_logits = np.stack(day_logits, 0)  # (S,G,C)
    w = day_mix_weights(fit, days, q, y, kernel, hooks, day_logits)
    L_mix = np.tensordot(w, day_logits, axes=(0, 0))
    if hooks.lambda_mix < 1.0:
        L_pool = build_locked_logits_s1(fit, days, q, y, kernel, hooks)
        L_mix = (1 - hooks.lambda_mix) * L_pool + hooks.lambda_mix * L_mix
    return L_mix.astype(np.float32), w


def _softmax(x, T):
    x = np.asarray(x, np.float64) / max(T, 1e-8)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def day_mix_weights(fit, days, q, y, kernel, hooks: S1Hooks, day_logits: np.ndarray):
    """Unlabeled day weights (TRANSDUCTIVE)."""
    S = len(fit)
    if hooks.day_mix_mode == "profile":
        # unit rate profile cosine sim target vs source
        def prof(x):
            return x.mean((0, 1)).ravel()

        pt = prof(q)
        sims = []
        for s in range(S):
            ps = prof(fit[s])
            a, b = pt - pt.mean(), ps - ps.mean()
            sims.append(float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)))
        return _softmax(np.asarray(sims), hooks.T_day)
    # sharpness: mean top1-top2 margin of row-softmax(L/0.2)
    margins = []
    for s in range(S):
        L = day_logits[s] / 0.2
        L = L - L.max(1, keepdims=True)
        P = np.exp(L)
        P = P / P.sum(1, keepdims=True)
        top2 = np.partition(P, -2, axis=1)[:, -2:]
        margins.append(float((top2[:, 1] - top2[:, 0]).mean()))
    return _softmax(np.asarray(margins), hooks.T_day)


def unit_w_dead(r_target, p=0.25):
    return np.clip(r_target, 0, 1) ** p


def split_half_reliability(raw: np.ndarray) -> np.ndarray:
    a = raw[:, :2].mean(1)
    b = raw[:, 2:].mean(1)
    U = a.shape[1]
    r = np.zeros(U)
    for u in range(U):
        xa, xb = a[:, u].ravel(), b[:, u].ravel()
        if xa.std() < 1e-8 or xb.std() < 1e-8:
            r[u] = 0.0
        else:
            r[u] = float(np.corrcoef(xa, xb)[0, 1])
    return np.nan_to_num(r, nan=0.0)
