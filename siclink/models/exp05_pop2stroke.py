"""Pop2Stroke-OCF: multi-trial population encoder → active-crop stroke decoder (exp05 S1).

ALLOW_KAGGLE_SUBMIT stays False. No sources/** edits.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


class UnitResBlock(nn.Module):
    def __init__(self, d: int, dropout: float = 0.1):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * 2)
        self.fc2 = nn.Linear(d * 2, d)
        self.attn = nn.MultiheadAttention(d, num_heads=4, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, U, D)
        h = self.n1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)
        h = self.n2(x)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h))))
        return x


class Pop2StrokeOCF(nn.Module):
    """Cross-unit transformer → 8×8 tokens → 64×64 active-crop stroke map."""

    def __init__(self, n_units: int, t_bins: int = 50, d_model: int = 64):
        super().__init__()
        self.n_units = n_units
        self.t_bins = t_bins
        # multi-scale temporal: 5ms raw + avg-pool 3 (~15ms)
        self.temp5 = nn.Sequential(
            nn.Conv1d(n_units, n_units, 9, padding=4, groups=n_units),
            nn.GELU(),
            nn.Conv1d(n_units, n_units, 1),
        )
        self.unit_in = nn.Linear(t_bins * 2 + 2, d_model)  # 5ms + 15ms + rate + burst
        self.blocks = nn.ModuleList([UnitResBlock(d_model) for _ in range(4)])
        self.to_spatial = nn.Linear(d_model, 8 * 8)  # per unit → contribute to 8x8
        self.mix = nn.Conv2d(1, 128, 1)
        self.up = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 16
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 32
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 64
            nn.Conv2d(32, 1, 3, padding=1),
        )
        self.alpha = nn.Parameter(torch.tensor(8.0))
        self.beta = nn.Parameter(torch.tensor(0.0))
        crop = torch.zeros(1, 1, 64, 64)
        crop[:, :, 11:54, 15:53] = 1.0
        self.register_buffer("crop", crop)

    def encode_units(self, x_btu: torch.Tensor) -> torch.Tensor:
        # x: (B, T, U) → (B, U, D)
        b, t, u = x_btu.shape
        assert u == self.n_units and t == self.t_bins
        xu = x_btu.transpose(1, 2)  # (B, U, T)
        h5 = self.temp5(xu)  # (B, U, T)
        # 15ms approx: avg pool over time then upsample
        h15 = F.avg_pool1d(xu, kernel_size=3, stride=1, padding=1)
        rate = xu[:, :, 4:40].mean(-1, keepdim=True)
        burst = (xu[:, :, 4:40] > 0).float().mean(-1, keepdim=True)
        feat = torch.cat([h5, h15, rate, burst], dim=-1)
        return self.unit_in(feat)

    def forward(self, x_btu: torch.Tensor) -> torch.Tensor:
        h = self.encode_units(x_btu)
        for blk in self.blocks:
            h = blk(h)
        # pool units → 8x8 canvas
        spatial = self.to_spatial(h).mean(1)  # (B, 64)
        canvas = spatial.view(-1, 1, 8, 8)
        logits = self.up(self.mix(canvas))
        # crisp contrast ramp; outer margin hard zero
        ink = torch.clamp(self.alpha * (logits - self.beta), 0.0, 1.0) * self.crop
        return ink


def ocf_diff_loss(pred: torch.Tensor, gt: torch.Tensor, *, warmup: bool = False) -> torch.Tensor:
    """Differentiable multi-scale oriented Soft-IoU with ±2 shift (fp32-safe)."""
    with torch.autocast(device_type=pred.device.type, enabled=False):
        p = pred.float().clamp(0, 1)
        g = gt.float().clamp(0, 1)
        bce = F.binary_cross_entropy(p.clamp(1e-4, 1 - 1e-4), g)
        # dice on crop
        inter = (p * g).sum(dim=(1, 2, 3))
        dice = (2 * inter + 1e-6) / (p.sum(dim=(1, 2, 3)) + g.sum(dim=(1, 2, 3)) + 1e-6)
        if warmup:
            return 0.5 * bce + 0.5 * (1.0 - dice.mean())

        # oriented gradients at σ≈1 via sobel-like kernels + max-pool σ≈{1,2,4}
        def edges(x):
            kx = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).view(1, 1, 3, 3) / 8
            ky = x.new_tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).view(1, 1, 3, 3) / 8
            dx = F.conv2d(x, kx, padding=1).abs()
            dy = F.conv2d(x, ky, padding=1).abs()
            d45 = F.conv2d(x, (kx + ky) * 0.5, padding=1).abs()
            d135 = F.conv2d(x, (kx - ky) * 0.5, padding=1).abs()
            e = torch.cat([dx, dy, d45, d135], 1)
            scales = [e]
            for k in (3, 5):  # ~σ 2,4
                scales.append(F.avg_pool2d(e, k, stride=1, padding=k // 2))
            return torch.cat(scales, 1)  # (B, 12, H, W)

        pe, ge = edges(p), edges(g)
        # max over shifts ±2
        best = None
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                ps = F.pad(pe, (2, 2, 2, 2))
                ps = ps[:, :, 2 + dy : 2 + dy + 64, 2 + dx : 2 + dx + 64]
                inter_e = torch.minimum(ps, ge).sum(dim=(1, 2, 3))
                union_e = torch.maximum(ps, ge).sum(dim=(1, 2, 3)).clamp_min(1e-6)
                score = inter_e / union_e
                best = score if best is None else torch.maximum(best, score)
        ocf = best.mean()
        return 0.15 * bce + 0.85 * (1.0 - ocf)


def bootstrap_pool_trials(stack: torch.Tensor, k: int, rng: torch.Generator | None = None) -> torch.Tensor:
    """stack (B, R, T, U) → pooled (B, T, U) with random K repeats + Huber-ish trim."""
    b, r, t, u = stack.shape
    k = min(k, r)
    idx = torch.randint(0, r, (b, k), generator=rng, device=stack.device)
    gather = stack.gather(1, idx[:, :, None, None].expand(-1, -1, t, u))
    # trimmed mean: drop highest |dev| trial if k>=6
    if k >= 6:
        med = gather.median(dim=1, keepdim=True).values
        dist = (gather - med).abs().mean(dim=(2, 3))
        keep = dist.argsort(dim=1)[:, : max(k - 1, 1)]
        gather = gather.gather(1, keep[:, :, None, None].expand(-1, -1, t, u))
    return gather.mean(1)
