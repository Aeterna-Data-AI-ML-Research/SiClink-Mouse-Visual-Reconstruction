"""EXP84_v4 losses: mean-normalized GI-Poisson NLL, rf reg, row-wise InfoNCE."""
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
    mean_normalize: bool = True,
) -> torch.Tensor:
    """counts/rates (B,U,W). Mean NLL; optionally / (U*W) so scale ~O(1)."""
    c = counts.clamp_min(0)
    mu = rates.clamp_min(1e-4)
    if reliability is None:
        ww = torch.ones(c.shape[1], device=c.device, dtype=c.dtype)
        cw = c * ww[None, :, None]
        mw = mu * ww[None, :, None]
    else:
        w = reliability.to(device=c.device, dtype=c.dtype)
        if w.ndim == 1:
            cw = c * w[None, :, None]
            mw = mu * w[None, :, None]
        else:
            cw = c * w[None]
            mw = mu * w[None]
    num = cw.sum((1, 2))
    den = mw.sum((1, 2)).clamp_min(1e-6)
    g = (num / den).clamp(clip[0], clip[1])
    gmu = g[:, None, None] * mu
    nll = (gmu - c * torch.log(gmu.clamp_min(1e-6))).sum((1, 2))
    if mean_normalize:
        nll = nll / float(c.shape[1] * c.shape[2])
    return nll.mean()


def rf_regularizer(xy: torch.Tensor, log_sig: torch.Tensor, scale: float = 0.01) -> torch.Tensor:
    """Pull centers mildly to origin; σ toward ~0.15."""
    target = 0.15
    sig = F.softplus(log_sig) + 0.05
    return scale * (xy**2).mean() + scale * ((sig - target) ** 2).mean()


def row_infonce_poisson(
    counts: torch.Tensor,
    rates: torch.Tensor,
    *,
    reliability: torch.Tensor | None = None,
    tau: float = 0.1,
) -> torch.Tensor:
    """Row-wise in-batch InfoNCE from gain-invariant Poisson LL matrix (B×B).

    M_ij ≈ (1/R) [ (Yr · log μ_j) - Sy_i log Sμ_j ] matching row diffs of GI Poisson LL
    under shared (mean-rate) gain approximation when flattened over (U,W).
    """
    c = counts.clamp_min(0)
    mu = rates.clamp_min(1e-4)
    B, U, W = c.shape
    if reliability is None:
        r = torch.ones(U, device=c.device, dtype=c.dtype)
    else:
        r = reliability.to(device=c.device, dtype=c.dtype)
        if r.ndim > 1:
            r = r.mean(-1)
    # flatten
    Yr = (c * r[None, :, None]).reshape(B, -1)  # B, F
    Mur = (mu * r[None, :, None]).reshape(B, -1)
    log_mu = torch.log(Mur.clamp_min(1e-6))
    Sy = Yr.sum(1)  # B
    Smu = Mur.sum(1)  # B
    R = float(r.sum() * W) if r.ndim == 1 else float(r.numel())
    # M_ij = (Yr_i · logμ_j - Sy_i log Sμ_j) / R
    M = (Yr @ log_mu.T - Sy[:, None] * torch.log(Smu[None, :].clamp_min(1e-6))) / max(R, 1.0)
    labels = torch.arange(B, device=c.device)
    return F.cross_entropy(M / tau, labels)


def calibrate_logit_std(L: np.ndarray, target_std: float) -> np.ndarray:
    """Scale L so double-centered std matches target (OOF-locked)."""
    X = L.astype(np.float64)
    X = X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()
    s = float(X.std())
    if s < 1e-8:
        return L.astype(np.float32)
    return (L.astype(np.float64) * (target_std / s)).astype(np.float32)


def gain_invariant_poisson_ll_np(
    counts: np.ndarray,
    rates: np.ndarray,
    reliability: np.ndarray | None = None,
    *,
    clip=(0.25, 4.0),
) -> np.ndarray:
    """Reuse v3 semantics: per-candidate gain. counts (N,U,W), rates (C,U,W)."""
    from siclink.exp84_forward_v1_twin.loss import gain_invariant_poisson_ll_np as _ll

    return _ll(counts, rates, reliability, clip=clip)
