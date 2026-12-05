"""Exact profiled-gain Poisson LL (mirrors scripts/run_exp29_gain39_timing.py:gain_ll)."""
from __future__ import annotations

import numpy as np
import torch


def gain_ll_numpy(count: np.ndarray, rate: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact numpy reference: rate floor 0.01; profiled gain along last axis."""
    rate = np.maximum(rate, 0.01)
    weighted = count * w
    return weighted @ np.log(rate).T - weighted.sum(1, keepdims=True) * np.log((rate * w).sum(1))


def profiled_gain_poisson_ll(c: torch.Tensor, r: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """
    PyTorch mirror of gain_ll.
    c: (B, D) counts, r: (N, D) rates, w: (D,) — returns (B, N).
    Floor on rate = 0.01 (exact exp29).
    """
    r = torch.clamp(r, min=0.01)
    w = w.reshape(1, -1)
    weighted = c * w  # B,D
    # weighted @ log(r).T
    log_r = torch.log(r)  # N,D
    term1 = weighted @ log_r.T  # B,N
    # - sum_d (c_d w_d) * log(sum_d r_nd w_d)
    mass = weighted.sum(dim=1, keepdim=True)  # B,1
    denom = (r * w).sum(dim=1)  # N
    term2 = mass * torch.log(denom).unsqueeze(0)  # B,N
    return term1 - term2


def poisson_kl_deviance(r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Non-negative Poisson KL: r - c + c log((c+eps)/(r+eps))."""
    eps = 1e-6
    return r - c + c * torch.log((c + eps) / (r + eps))


def add_evidence(base: np.ndarray, other: np.ndarray, weight: float | None = 0.5) -> np.ndarray:
    """Exact exp32_gaussian.add_evidence."""
    other = other - other.mean(1, keepdims=True)
    scaled = other * base.std(1, keepdims=True) / np.maximum(other.std(1, keepdims=True), 1e-8)
    return scaled if weight is None else base + weight * scaled
