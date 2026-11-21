"""MPS-friendly oriented-contour Soft-IoU + BCE (OCF-aligned surrogate)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def _gauss_deriv_kernel(k: int, sigma: float, theta_deg: float) -> torch.Tensor:
    """Exact directional Gaussian derivative filter (1,1,k,k)."""
    assert k % 2 == 1
    half = k // 2
    coords = torch.arange(-half, half + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    th = math.radians(theta_deg)
    # rotate so derivative axis aligns with theta
    x_t = xx * math.cos(th) + yy * math.sin(th)
    y_t = -xx * math.sin(th) + yy * math.cos(th)
    g = torch.exp(-(x_t * x_t + y_t * y_t) / (2.0 * sigma * sigma))
    # first derivative along x_t
    d = (-x_t / (sigma * sigma)) * g
    d = d - d.mean()
    n = d.abs().sum().clamp_min(1e-8)
    return (d / n).view(1, 1, k, k)


class OrientedContourBank(nn.Module):
    """Frozen 12-filter bank: σ∈{1,2,4} × θ∈{0,45,90,135}."""

    def __init__(self, kernel_size: int = 17):
        super().__init__()
        filters = []
        for sigma in (1.0, 2.0, 4.0):
            for theta in (0.0, 45.0, 90.0, 135.0):
                filters.append(_gauss_deriv_kernel(kernel_size, sigma, theta))
        weight = torch.cat(filters, dim=0)  # (12,1,k,k)
        self.conv = nn.Conv2d(1, 12, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        with torch.no_grad():
            self.conv.weight.copy_(weight)
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def magnitudes(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,1,H,W) in [0,1] → (B,12,H,W) |F*x|."""
        return self.conv(x).abs()


def soft_iou(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Elementwise Soft-IoU over last dims; returns mean over batch."""
    inter = torch.minimum(a, b).flatten(1).sum(1)
    union = (a + b - torch.minimum(a, b)).flatten(1).sum(1)
    return (inter / (union + eps)).mean()


class OrientedContourLoss(nn.Module):
    """Shift-tolerant (±1 px via 3×3 max-pool) Soft-IoU + 0.25 BCE on crop logits."""

    def __init__(self, bce_weight: float = 0.25):
        super().__init__()
        self.bank = OrientedContourBank()
        self.bce_weight = bce_weight

    def forward(self, logits: torch.Tensor, targets01: torch.Tensor) -> torch.Tensor:
        """
        logits: (B,1,H,W) raw
        targets01: (B,1,H,W) in {0,1}
        """
        p = torch.sigmoid(logits)
        y = targets01
        a = self.bank.magnitudes(p)
        b = self.bank.magnitudes(y)
        # ±1 px shift tolerance
        a = F.max_pool2d(a, kernel_size=3, stride=1, padding=1)
        b = F.max_pool2d(b, kernel_size=3, stride=1, padding=1)
        iou = soft_iou(a, b)
        bce = F.binary_cross_entropy_with_logits(logits, y)
        return (1.0 - iou) + self.bce_weight * bce
