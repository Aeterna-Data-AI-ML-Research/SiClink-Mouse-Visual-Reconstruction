"""Gain-invariant Poisson NLL + helpers."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def gain_invariant_poisson_nll(
    counts: torch.Tensor,
    rates: torch.Tensor,
    *,
    reliability: torch.Tensor | None = None,
    clip=(0.25, 4.0),
) -> torch.Tensor:
    """Profile out per-trial scalar arousal gain.

    counts, rates: (B, U, T) non-negative. Returns mean NLL over batch.
    g_i = sum(c) / sum(μ) clipped to ``clip``.
    """
    c = counts.clamp_min(0)
    mu = rates.clamp_min(1e-4)
    if reliability is None:
        w = torch.ones(c.shape[1], device=c.device, dtype=c.dtype)
    else:
        w = reliability.to(device=c.device, dtype=c.dtype)
    # weight over units; broadcast over time
    cw = c * w[None, :, None]
    mw = mu * w[None, :, None]
    num = cw.sum((1, 2))
    den = mw.sum((1, 2)).clamp_min(1e-6)
    g = (num / den).clamp(clip[0], clip[1])
    gmu = g[:, None, None] * mu
    # Poisson NLL without log-factorial: gmu - c*log(gmu)
    nll = (gmu - c * torch.log(gmu.clamp_min(1e-6))).sum((1, 2))
    return nll.mean()


def rf_regularizer(xy: torch.Tensor, log_sigma: torch.Tensor) -> torch.Tensor:
    """Mild pull of centers toward origin and sigma toward ~0.35."""
    return 0.01 * (xy**2).mean() + 0.01 * ((F.softplus(log_sigma) - 0.35) ** 2).mean()


def session_gain_reg(sess_gain_weight: torch.Tensor) -> torch.Tensor:
    """Encourage softplus(w)+0.25 ≈ 1 → softplus(w)≈0.75 → w≈log(e^0.75-1)."""
    target = math_log_expm1(0.75)
    return 0.01 * ((sess_gain_weight - target) ** 2).mean()


def math_log_expm1(x: float) -> float:
    # log(exp(x)-1)
    import math

    return math.log(math.expm1(x))


def row_z(L: np.ndarray) -> np.ndarray:
    x = L.astype(np.float64)
    mu = x.mean(1, keepdims=True)
    sd = x.std(1, keepdims=True) + 1e-6
    return ((x - mu) / sd).astype(np.float32)


def gain_invariant_poisson_ll_np(
    counts: np.ndarray,
    rates: np.ndarray,
    reliability: np.ndarray | None = None,
    *,
    clip=(0.25, 4.0),
) -> np.ndarray:
    """counts (N,U,T) or (N,U*T); rates (C,U,T). Returns LL (N,C).

    Profiles a single gain per (query, candidate) using candidate-specific μ
    via the closed form against that candidate's predicted rate.
    """
    c = np.asarray(counts, np.float64)
    r = np.asarray(rates, np.float64)
    if c.ndim == 2:
        # (N, F) with F=U*T — reshape using rates
        U, T = r.shape[1], r.shape[2]
        c = c.reshape(len(c), U, T)
    N, U, T = c.shape
    C = r.shape[0]
    if reliability is None:
        w = np.ones(U, np.float64)
    else:
        w = np.asarray(reliability, np.float64)
    out = np.empty((N, C), np.float64)
    c_wsum = (c * w[None, :, None]).sum((1, 2))  # N
    chunk = 64
    for c0 in range(0, C, chunk):
        c1 = min(C, c0 + chunk)
        mu = np.maximum(r[c0:c1], 1e-4)  # Cc,U,T
        mw = (mu * w[None, :, None]).sum((1, 2))  # Cc
        # g_ic = c_wsum_i / mw_c
        g = np.clip(c_wsum[:, None] / np.maximum(mw[None, :], 1e-6), clip[0], clip[1])
        gmu = g[:, :, None, None] * mu[None]  # N,Cc,U,T
        ll = (
            (c[:, None] * w[None, :, None]) * np.log(np.maximum(gmu, 1e-6))
            - g[:, :, None, None] * (mu[None] * w[None, :, None])
        ).sum((-2, -1))
        out[:, c0:c1] = ll
    return out.astype(np.float32)
