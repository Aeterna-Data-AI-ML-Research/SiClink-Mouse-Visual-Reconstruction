"""STA-anchored 2D ResUNet stroke reconstructor (exp04 Model 4A).

ALLOW_KAGGLE_SUBMIT stays False. Vendor sources/** untouched.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def compute_sta_maps(
    spike_rates: np.ndarray,
    glyph_ids: np.ndarray,
    bin_pics_u8: np.ndarray,
    *,
    grid: int = 16,
) -> np.ndarray:
    """Per-unit STA: corr(unit rate, downsampled binary glyph) → (U, grid, grid).

    spike_rates: (N, U) active-window mean rates
    glyph_ids: (N,) int
    bin_pics_u8: (G, 64, 64) uint8 white-on-black
    """
    n, u = spike_rates.shape
    g = torch.from_numpy((bin_pics_u8.astype(np.float32) / 255.0)[glyph_ids])  # (N,64,64)
    g_ds = F.adaptive_avg_pool2d(g[:, None], (grid, grid)).squeeze(1).numpy()  # (N,g,g)
    # center rates and glyphs
    r = spike_rates.astype(np.float64)
    r = r - r.mean(0, keepdims=True)
    x = g_ds.reshape(n, -1).astype(np.float64)
    x = x - x.mean(0, keepdims=True)
    # STA ≈ (X^T R) / (N * std)
    denom = max(n - 1, 1)
    sta = (x.T @ r) / denom  # (grid*grid, U)
    maps = sta.T.reshape(u, grid, grid).astype(np.float32)
    # L2 normalize per unit
    norms = np.linalg.norm(maps.reshape(u, -1), axis=1, keepdims=True) + 1e-8
    maps = maps / norms.reshape(u, 1, 1)
    return maps


class DepthwiseTemporalStem(nn.Module):
    """(B, U, T) → (B, U, D) via depthwise temporal conv + pointwise mix."""

    def __init__(self, n_units: int, t_bins: int = 50, d_out: int = 32):
        super().__init__()
        self.dw = nn.Conv1d(n_units, n_units, kernel_size=9, padding=4, groups=n_units)
        self.pw = nn.Conv1d(n_units, n_units, kernel_size=1)
        self.proj = nn.Linear(t_bins, d_out)
        self.n_units = n_units

    def forward(self, x):
        # x: (B, T, U) or (B, U, T)
        if x.shape[-1] == self.n_units:
            x = x.transpose(1, 2)  # (B, U, T)
        h = F.gelu(self.dw(x))
        h = F.gelu(self.pw(h))
        return self.proj(h)  # (B, U, D)


class STACanvas(nn.Module):
    """Splat unit embeddings onto 16×16 retinotopic grid via STA + learnable delta."""

    def __init__(self, n_units: int, d_emb: int = 32, grid: int = 16, unit_drop: float = 0.15):
        super().__init__()
        self.grid = grid
        self.unit_drop = unit_drop
        self.register_buffer("sta", torch.zeros(n_units, grid, grid))
        self.delta = nn.Parameter(torch.zeros(n_units, grid, grid))
        self.gain = nn.Parameter(torch.ones(n_units))
        self.out = nn.Conv2d(d_emb, 64, 1)

    def set_sta(self, maps: np.ndarray):
        t = torch.from_numpy(maps.astype(np.float32))
        self.sta.copy_(t)

    def forward(self, unit_emb):
        # unit_emb: (B, U, D)
        b, u, d = unit_emb.shape
        mask = self.sta + self.delta  # (U, G, G)
        if self.training and self.unit_drop > 0:
            keep = (torch.rand(b, u, 1, 1, device=unit_emb.device) > self.unit_drop).float()
            jitter = 1.0 + 0.1 * torch.randn(b, u, 1, 1, device=unit_emb.device)
            w = keep * jitter * self.gain.view(1, u, 1, 1)
        else:
            w = self.gain.view(1, u, 1, 1)
        # w: (B|1, U, 1, 1) → (B|1, U, 1) so it broadcasts over D
        # canvas: sum_u emb_u * mask_u → (B, D, G, G)
        canvas = torch.einsum("bud,ugh->bdgh", unit_emb * w.squeeze(-1), mask)
        return self.out(canvas)


class ResBlock2d(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GroupNorm(8, c),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class STAResUNet(nn.Module):
    """16×16 → 64×64 stroke reconstructor with mid self-attention."""

    def __init__(self, n_units: int, t_bins: int = 50, d_emb: int = 32):
        super().__init__()
        self.stem = DepthwiseTemporalStem(n_units, t_bins=t_bins, d_out=d_emb)
        self.canvas = STACanvas(n_units, d_emb=d_emb, grid=16)
        self.enc1 = ResBlock2d(64)
        self.down = nn.Conv2d(64, 128, 3, stride=2, padding=1)  # 8×8
        self.mid = ResBlock2d(128)
        self.attn = nn.MultiheadAttention(128, num_heads=4, batch_first=True)
        self.up = nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1)  # 16×16
        self.dec1 = ResBlock2d(64)
        self.to64 = nn.Sequential(
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 1, 3, padding=1),
        )
        # active crop bias toward [11:54, 15:53]
        self.register_buffer(
            "crop_mask",
            torch.zeros(1, 1, 64, 64),
        )
        self.crop_mask[:, :, 11:54, 15:53] = 1.0

    def set_sta(self, maps: np.ndarray):
        self.canvas.set_sta(maps)

    def forward(self, spikes_btu):
        # spikes: (B, T, U) Anscombe / RankGauss
        unit_emb = self.stem(spikes_btu)
        h = self.canvas(unit_emb)
        h = self.enc1(h)
        m = self.down(h)
        m = self.mid(m)
        b, c, gh, gw = m.shape
        tok = m.flatten(2).transpose(1, 2)
        tok, _ = self.attn(tok, tok, tok, need_weights=False)
        m = tok.transpose(1, 2).view(b, c, gh, gw)
        h = self.dec1(self.up(m) + h)
        logits = self.to64(h)
        # soft crop emphasis
        return torch.sigmoid(logits) * (0.25 + 0.75 * self.crop_mask)


def oriented_contour_soft_iou_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Cheap Soft-IoU + BCE (pred, gt in [0,1], shape B,1,H,W). Autocast-safe."""
    # BCE is unsafe under autocast; force fp32 outside the AMP region.
    with torch.autocast(device_type=pred.device.type, enabled=False):
        pred32 = pred.float().clamp(1e-4, 1.0 - 1e-4)
        gt32 = gt.float()
        bce = F.binary_cross_entropy(pred32, gt32)
        # shift-tolerant MaxPool approx ±2 px
        pred_p = F.max_pool2d(pred32, 5, stride=1, padding=2)
        gt_p = F.max_pool2d(gt32, 5, stride=1, padding=2)
        inter = (pred_p * gt_p).sum(dim=(1, 2, 3))
        union = (pred_p + gt_p - pred_p * gt_p).sum(dim=(1, 2, 3)).clamp_min(1e-6)
        soft_iou = (inter / union).mean()
        return 0.8 * (1.0 - soft_iou) + 0.2 * bce
