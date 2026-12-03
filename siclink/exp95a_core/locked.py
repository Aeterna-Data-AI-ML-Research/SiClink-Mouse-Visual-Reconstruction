"""Modular locked time_bank + view + score_time with injectable covariance hooks."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.linalg import solve

from itertools import combinations

from scripts.exp32_gaussian import signed_templates, add_evidence
from scripts.exp50_temporal_filters import time_components, project
from siclink.exp28_krr_assign.features import krr, reliability
from scripts.exp32_day_mixture import evidence
from scipy.linalg import solve as _solve


def gain_ll(count, rate, w):
    """Inline of scripts.run_exp29_gain39_timing.gain_ll (avoids torch import chain)."""
    rate = np.maximum(rate, 0.01)
    weighted = count * w
    return weighted @ np.log(rate).T - weighted.sum(1, keepdims=True) * np.log((rate * w).sum(1))


def _prior(fit):
    maps = []
    for x in fit:
        x = x - x.mean((0, 1))
        u, v = x[:, 0], x[:, 1]
        cov = (u.T @ u + v.T @ v) / (2 * len(x))
        cross = (u.T @ v + v.T @ u) / (2 * len(x))
        maps.append(_solve(cov + 0.15 * np.eye(len(cov)), cross, assume_a="pos"))
    return np.mean(maps, 0)


def _transfer(source, target):
    result = []
    for a, b, c, d in [(0, 1, 2, 3), (2, 3, 0, 1)]:
        x, y = target[:, a], target[:, b]
        mu = (x.mean(0) + y.mean(0)) * 0.5
        x, y = x - mu, y - mu
        cov = (x.T @ x + y.T @ y) / (2 * len(x))
        cross = (x.T @ y + y.T @ x) / (2 * len(x))
        reg = 0.25 * cov.diagonal().mean() * np.eye(len(cov))
        mapper = _solve(cov + reg, cross + reg @ source, assume_a="pos")
        result.append(((target[:, [c, d]] - mu) @ mapper + mu).astype("f"))
    return np.maximum(np.concatenate(result, axis=1), 0)


def corrected_counts(fit, q, arm):
    """Inline of exp74.corrected_counts — avoids importing sklearn via exp74_t2."""
    source = _prior(fit)
    if arm in ("source", "both"):
        source = np.mean(
            [_prior([x[:, pair] for x in fit]) for pair in combinations(range(fit[0].shape[1]), 2)],
            0,
        )
    orders = [[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]] if arm in ("target", "both") else [[0, 1, 2, 3]]
    arrays = [
        _transfer(source, q[:, order])[:, np.argsort(np.roll(order, -2))] for order in orders
    ]
    return 0.75 * q + 0.25 * np.mean(arrays, 0)


@dataclass
class CovHooks:
    """Covariance / feature hooks for atomic levers. All defaults = stock behavior."""

    beta_drift: float = 0.0  # L1a: add β * Σ_day-drift to cov (view + score_time)
    beta_target_within: float = 0.0  # L1b TRANSDUCTIVE blend target-day within cov
    r_cross_diag_scale: bool = True  # L1a: scale view feature dims by source r_cross (view only)
    shrink_diag: float = 0.40  # GaussianEncoder uses .4 diag mix; L3a may lower
    cov_ridge: float = 0.03
    # L3a TRANSDUCTIVE: extra within residuals from same-session task1 (flattened Anscombe feats)
    extra_within_cov: Optional[np.ndarray] = None  # (D,D) to pool into view covs
    extra_within_weight: float = 0.0
    # L2b: optional pre-onset residualized raw counts (G,R,U,T) replacing input to time_bank
    # handled outside via raw mutation
    tag: str = "INDUCTIVE"

    def mark_transductive(self):
        if self.beta_target_within > 0 or self.extra_within_weight > 0:
            self.tag = "TRANSDUCTIVE"


def _within_cov(x: np.ndarray) -> np.ndarray:
    """x: (G,R,D) → within-glyph repeat residual cov (D,D)."""
    m = x.mean(1)
    e = (x - m[:, None]).reshape(-1, x.shape[-1])
    return e.T @ e / (len(m) * (x.shape[1] - 1))


def day_drift_cov(standard_means: list[np.ndarray]) -> np.ndarray:
    """Between-day drift cov of standardized glyph means. INDUCTIVE on source days.
    standard_means: list of (G,D) day means already z-scored per session.
    """
    M = np.stack(standard_means, 0)  # (S,G,D)
    bar = M.mean(0)  # (G,D)
    d = (M - bar[None]).reshape(-1, M.shape[-1])
    return d.T @ d / max(len(d) - 1, 1)


def source_r_cross(standard_means: list[np.ndarray]) -> np.ndarray:
    """Per-dimension cross-day stability (mean pairwise corr of glyph-tuning)."""
    S = len(standard_means)
    D = standard_means[0].shape[1]
    rs = []
    for a in range(S):
        for b in range(a + 1, S):
            A, B = standard_means[a], standard_means[b]
            r = np.zeros(D)
            for u in range(D):
                if A[:, u].std() < 1e-8 or B[:, u].std() < 1e-8:
                    r[u] = 0.0
                else:
                    r[u] = float(np.corrcoef(A[:, u], B[:, u])[0, 1])
            rs.append(np.nan_to_num(r, nan=0.0))
    return np.mean(rs, 0)


class HookedGaussianEncoder:
    """Copy of exp32 GaussianEncoder with CovHooks."""

    def __init__(self, fit, kernel, hooks: CovHooks):
        self.hooks = hooks
        self.fit_repeats = fit[0].shape[1]
        self.train = [2 * np.sqrt(s + 0.375) for s in fit]
        self.means = [s.mean(1) for s in self.train]
        self.gains = [m.mean(0) for m in self.means]
        self.scales = [np.maximum(m.std(0), 0.08) for m in self.means]
        self.standard = [(s - g) / d for s, g, d in zip(self.train, self.gains, self.scales)]
        self.pooled = np.mean([x.mean(1) for x in self.standard], 0)
        self.kt, self.kc = signed_templates(self.pooled, kernel)
        self.kernel = kernel
        self.covs = []
        for norm in self.standard:
            residual = (norm - norm.mean(1, keepdims=True)).reshape(-1, norm.shape[-1])
            cov = residual.T @ residual / (len(norm) * (norm.shape[1] - 1))
            self.covs.append(cov)
        means = [x.mean(1) for x in self.standard]
        self.sigma_drift = day_drift_cov(means)
        self.r_cross = source_r_cross(means)

    def _regularize(self, cov):
        h = self.hooks
        sh = h.shrink_diag
        cov = (1 - sh) * cov + sh * np.diag(np.maximum(np.diag(cov), 0.1)) + h.cov_ridge * np.eye(len(cov))
        if h.beta_drift > 0:
            cov = cov + h.beta_drift * self.sigma_drift
        if h.extra_within_cov is not None and h.extra_within_weight > 0:
            if h.extra_within_cov.shape == cov.shape:
                w = h.extra_within_weight
                cov = (1 - w) * cov + w * h.extra_within_cov
        return cov

    def likelihood(self, trials, session, unseen, weight, target_within=None):
        h = self.hooks
        if session is None:
            raw = 2 * np.sqrt(trials + 0.375)
            center = raw.mean((0, 1))
            data = raw.mean(1)
            observed_var = data.var(0)
            noise = raw.var(1, ddof=1).mean(0)
            scale = np.sqrt(
                np.maximum(
                    observed_var + noise * (1 / self.fit_repeats - 1 / raw.shape[1]),
                    0.08**2,
                )
            )
            query = (data - center) / scale
            template = 0.75 * self.kt + 0.25 * self.pooled
            cov = np.mean(self.covs, axis=0)
            if target_within is not None and h.beta_target_within > 0:
                cov = (1 - h.beta_target_within) * cov + h.beta_target_within * target_within
                h.tag = "TRANSDUCTIVE"
        else:
            raw = 2 * np.sqrt(trials + 0.375)
            query = (raw.mean(1) - self.gains[session]) / self.scales[session]
            own = signed_templates(self.standard[session].mean(1), self.kernel)
            template = 0.5 * (own[int(unseen)] + (self.kc if unseen else self.kt))
            cov = 0.5 * (self.covs[session] + np.mean(self.covs, 0))
        if h.r_cross_diag_scale and h.beta_drift > 0:
            # downweight chronically drifting dims in the query/template (view-only)
            wdim = np.clip(self.r_cross, 0, 1) ** 0.5
            wdim = wdim / max(float(wdim.mean()), 1e-6)
            query = query * wdim
            template = template * wdim
        cov = self._regularize(cov)
        transform = solve(cov, (template * np.sqrt(weight)).T, assume_a="pos")
        return (query * np.sqrt(weight)) @ transform


def hooked_evidence(fit, observed, kernel, w, hooks: CovHooks, target_within=None):
    """Day-mixture evidence with optional Σ_drift / Σ_within^(target) on covariance."""
    from scripts.exp32_day_mixture import source_weights

    transformed = [2 * np.sqrt(x + 0.375) for x in fit]
    target = 2 * np.sqrt(observed + 0.375)
    weights = source_weights(transformed, target)
    standard = []
    cov = []
    for x in transformed:
        m = x.mean(1)
        std = np.maximum(m.std(0), 0.08)
        z = (x - m.mean(0)) / std
        standard.append(z.mean(1))
        res = (z - z.mean(1, keepdims=True)).reshape(-1, x.shape[-1])
        cov.append(res.T @ res / (len(x) * (x.shape[1] - 1)))
    template = np.tensordot(weights, np.array(standard), axes=1)
    template = 0.75 * signed_templates(template, kernel)[0] + 0.25 * template
    covariance = np.tensordot(weights, np.array(cov), axes=1)
    if hooks.beta_drift > 0:
        # between-day drift of standardized day means (INDUCTIVE on source days)
        means = np.stack(standard, 0)
        bar = means.mean(0)
        d = (means - bar[None]).reshape(-1, means.shape[-1])
        sigma_d = d.T @ d / max(len(d) - 1, 1)
        covariance = covariance + hooks.beta_drift * sigma_d
    if target_within is not None and hooks.beta_target_within > 0:
        covariance = (1 - hooks.beta_target_within) * covariance + hooks.beta_target_within * target_within
        hooks.tag = "TRANSDUCTIVE"
    if hooks.extra_within_cov is not None and hooks.extra_within_weight > 0:
        if hooks.extra_within_cov.shape == covariance.shape:
            ew = hooks.extra_within_weight
            covariance = (1 - ew) * covariance + ew * hooks.extra_within_cov
            hooks.tag = "TRANSDUCTIVE"
    sh = hooks.shrink_diag
    covariance = (1 - sh) * covariance + sh * np.diag(np.maximum(np.diag(covariance), 0.1)) + hooks.cov_ridge * np.eye(
        len(w)
    )
    var = target.mean(1).var(0) + target.var(1, ddof=1).mean(0) * (
        1 / fit[0].shape[1] - 1 / target.shape[1]
    )
    query = (target.mean(1) - target.mean((0, 1))) / np.sqrt(np.maximum(var, 0.08**2))
    if hooks.r_cross_diag_scale and hooks.beta_drift > 0:
        r = source_r_cross(standard)
        wdim = np.clip(r, 0, 1) ** 0.5
        wdim = wdim / max(float(wdim.mean()), 1e-6)
        query = query * wdim
        template = template * wdim
    return (query * np.sqrt(w)) @ solve(covariance, (template * np.sqrt(w)).T, assume_a="pos")


def hooked_view(fit, query, kernel, session, hooks: CovHooks, baseline=True, target_within=None):
    """Stock view with HookedGaussianEncoder / hooked day-mixture evidence under CovHooks."""
    gaussian = HookedGaussianEncoder(fit, kernel, hooks)
    means = [x.mean(1) for x in fit]
    z = 2 * np.sqrt(query + 0.375)
    if session is None:
        variance = z.mean(1).var(0) + z.var(1, ddof=1).mean(0) * (
            1 / fit[0].shape[1] - 1 / query.shape[1]
        )
        features = (z.mean(1) - z.mean((0, 1))) / np.sqrt(np.maximum(variance, 0.08**2))
        template = 0.75 * gaussian.kt + 0.25 * gaussian.pooled
        if baseline:
            m = np.mean(means, axis=0)
            rates = 0.75 * krr(m, kernel)[0] + 0.25 * m
            counts = query.sum(1)
            rates *= np.clip(
                (counts.mean(0) / query.shape[1] + 0.001) / (rates.mean(0) + 0.001), 0.25, 4
            )
            w = reliability(m, np.mean([x[:, 0] for x in fit], axis=0), kernel, power=0.75)
            hooks_on = (
                hooks.beta_drift > 0
                or hooks.beta_target_within > 0
                or hooks.extra_within_weight > 0
            )
            if hooks_on:
                tw = target_within
                if tw is None and hooks.beta_target_within > 0:
                    tw = _within_cov(z)
                gauss = hooked_evidence(fit, query, kernel, w, hooks, target_within=tw)
            else:
                gauss = evidence(fit, query, kernel, w)
            logits = add_evidence(gain_ll(counts, rates, w), gauss)
    else:
        features = (z.mean(1) - gaussian.gains[session]) / gaussian.scales[session]
        template = 0.5 * (
            signed_templates(gaussian.standard[session].mean(1), kernel)[0] + gaussian.kt
        )
        if baseline:
            gain = [np.maximum(m.mean(0), 0.001) for m in means]
            pool = krr(np.mean([m / g for m, g in zip(means, gain)], 0), kernel)[0]
            rates = 0.5 * (krr(means[session], kernel)[0] + pool * gain[session])
            w = reliability(means[session], fit[session][:, 0], kernel, power=0.5)
            logits = add_evidence(
                gain_ll(query[:, 0], rates, w),
                gaussian.likelihood(query, session, False, w),
            )
    return features.astype("f"), template.astype("f"), logits if baseline else None


def hooked_score_time(days, filt, query, kernel, session, hooks: CovHooks, target_within_proj=None):
    """score_time with optional drift / target-within cov blend."""
    xs = [project(x, filt) for x in days]
    obs = project(query, filt)
    means = []
    cov = []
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
    # INDUCTIVE day-drift on projected means
    if hooks.beta_drift > 0:
        # do NOT double-count GEVP between-day; only add residual drift of projected means
        M = np.stack(means, 0)
        bar = M.mean(0)
        d = (M - bar[None]).reshape(-1, M.shape[-1])
        sigma_d = d.T @ d / max(len(d) - 1, 1)
        c = c + hooks.beta_drift * sigma_d
    if target_within_proj is not None and hooks.beta_target_within > 0:
        c = (1 - hooks.beta_target_within) * c + hooks.beta_target_within * target_within_proj
        hooks.tag = "TRANSDUCTIVE"
    mean = 0.75 * signed_templates(m, kernel)[0] + 0.25 * m
    x = obs.mean(1)
    x = x - (x.mean(0) if session is None else xs[session].mean((0, 1)))
    sh = hooks.shrink_diag
    # stock uses .55/.45; map shrink_diag≈0.40 ≈ stock
    c = (1 - sh) * c + sh * np.diag(c.diagonal()) + max(0.025, 0.2 * np.median(c.diagonal())) * np.eye(
        len(c)
    )
    return x @ solve(c, mean.T, assume_a="pos")


def build_locked_logits(fit, days, q, y, kernel, hooks: CovHooks | None = None):
    """Locked exp76 time evidence: view(corrected_counts) + score_time @ 0.75."""
    hooks = hooks or CovHooks()
    hooks.mark_transductive()
    locked_q = corrected_counts(fit, q, "locked")
    # target-day within covs (TRANSDUCTIVE) in Anscombe / projected spaces
    z_q = 2 * np.sqrt(locked_q + 0.375)
    tw = _within_cov(z_q) if hooks.beta_target_within > 0 else None
    l_view = hooked_view(fit, locked_q, kernel, None, hooks, target_within=tw)[2]
    filters = time_components(days, "t2")
    tw_p = None
    if hooks.beta_target_within > 0:
        obs = project(y, filters)
        tw_p = _within_cov(obs)
    l_time = hooked_score_time(days, filters, y, kernel, None, hooks, target_within_proj=tw_p)
    return add_evidence(l_view, l_time, 0.75).astype(np.float32)


def fuse_matcher(l_locked: np.ndarray, neural: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    return add_evidence(l_locked, neural, alpha).astype(np.float32)


def extract_neural_from_cache(L_locked: np.ndarray, L_match: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    """Invert add_evidence approximately to recover pre-scale neural logits.

    add_evidence: scaled = center(neural) * base.std / neural.std; out = base + α*scaled
    → scaled = (L_match - L_locked) / α
    We return scaled (already row-std-matched to L_locked) as the 'neural' channel for re-fuse
    with a NEW locked base via add_evidence(new_locked, scaled, α) after undoing the old scale:

    For re-fuse with new base B': we want B' + α * center(N) * B'.std / N.std.
    Using scaled_old = center(N)*B.std/N.std, center(N)/N.std = scaled_old / B.std
    → contribution = scaled_old * (B'.std / B.std)
    """
    return ((L_match - L_locked) / alpha).astype(np.float32)


def refuse_with_new_locked(L_locked_new: np.ndarray, L_locked_old: np.ndarray, L_match_old: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    scaled_old = extract_neural_from_cache(L_locked_old, L_match_old, alpha)
    # rescale to new locked row stds
    std_old = np.maximum(L_locked_old.std(1, keepdims=True), 1e-8)
    std_new = np.maximum(L_locked_new.std(1, keepdims=True), 1e-8)
    neural_for_new = scaled_old * (std_new / std_old)
    return fuse_matcher(L_locked_new, neural_for_new, alpha)
