"""exp01_v2: leak-free residual spatio-temporal bi-encoder (no session FiLM)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT
from siclink.postprocess import ACTIVE_CROP

assert ALLOW_KAGGLE_SUBMIT is False


@dataclass
class Exp01V2Config:
    n_units: int
    d_spatial: int = 96
    d_trial: int = 192
    d_attn: int = 128
    n_queries: int = 4
    dropout: float = 0.3
    crop_h: int = ACTIVE_CROP[1] - ACTIVE_CROP[0]  # 43
    crop_w: int = ACTIVE_CROP[3] - ACTIVE_CROP[2]  # 38


class SEGate(nn.Module):
    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(ch, max(ch // r, 8)),
            nn.GELU(),
            nn.Linear(max(ch // r, 8), ch),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        w = self.fc(x).unsqueeze(-1)
        return x * w


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, ch: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.dw = nn.Conv1d(ch, ch, kernel_size=kernel, padding=pad, dilation=dilation, groups=ch)
        self.pw = nn.Conv1d(ch, ch, kernel_size=1)
        self.norm = nn.GroupNorm(min(8, ch), ch)
        self.drop = nn.Dropout(dropout)
        self.se = SEGate(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x)
        y = self.pw(y)
        y = self.norm(y)
        y = F.gelu(y)
        y = self.drop(y)
        y = self.se(y)
        return x + y


class MultiQueryTemporalPool(nn.Module):
    def __init__(self, ch: int, d_attn: int, n_queries: int, d_out: int):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, d_attn) * 0.02)
        self.to_k = nn.Linear(ch, d_attn)
        self.to_v = nn.Linear(ch, d_attn)
        self.out = nn.Linear(n_queries * d_attn, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T) → (B, d_out)
        xt = x.transpose(1, 2)  # (B, T, C)
        k = self.to_k(xt)
        v = self.to_v(xt)
        q = self.queries.unsqueeze(0).expand(xt.size(0), -1, -1)  # (B, Q, D)
        attn = torch.softmax(q @ k.transpose(1, 2) / (k.size(-1) ** 0.5), dim=-1)
        pooled = attn @ v  # (B, Q, D)
        return self.out(pooled.reshape(pooled.size(0), -1))


class BrainEncoder(nn.Module):
    """Per-trial ST encoder; call with (B*k, N, 50), then pool trials externally."""

    def __init__(self, cfg: Exp01V2Config):
        super().__init__()
        self.cfg = cfg
        self.spatial = nn.Sequential(
            nn.Conv1d(cfg.n_units, cfg.d_spatial, kernel_size=1),
            nn.GroupNorm(min(8, cfg.d_spatial), cfg.d_spatial),
            nn.GELU(),
        )
        self.pos = nn.Parameter(torch.zeros(1, cfg.d_spatial, 50))
        nn.init.normal_(self.pos, std=0.02)
        self.block1 = DepthwiseSeparableConv1d(cfg.d_spatial, kernel=5, dilation=1, dropout=cfg.dropout)
        self.block2 = DepthwiseSeparableConv1d(cfg.d_spatial, kernel=5, dilation=2, dropout=cfg.dropout)
        self.pool = MultiQueryTemporalPool(cfg.d_spatial, cfg.d_attn, cfg.n_queries, cfg.d_trial)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N_units, 50) → (B, d_trial) L2-normalized trial embedding."""
        h = self.spatial(x) + self.pos
        h = self.block1(h)
        h = self.block2(h)
        z = self.pool(h)
        z = self.drop(z)
        return F.normalize(z, dim=-1)


class GlyphEncoder(nn.Module):
    """Shared 2D CNN over active-crop binary glyphs → d_out L2 embedding."""

    def __init__(self, d_out: int = 192, crop_h: int = 43, crop_w: int = 38):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 96, 3, padding=1),
            nn.GELU(),
            # (1,1) GAP — MPS AdaptiveAvgPool requires divisible sizes for >1
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Linear(96, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x).flatten(1)
        return F.normalize(self.fc(h), dim=-1)


class StrokeRefineHead(nn.Module):
    """Residual crop logits: frozen/linear SVD anchor + learnable refine gated by alpha."""

    def __init__(self, d_in: int, crop_h: int, crop_w: int):
        super().__init__()
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.n_pix = crop_h * crop_w
        # compact residual (keeps per-mouse brain+heads under 800K)
        self.refine = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.GELU(),
            nn.Linear(256, self.n_pix),
        )
        self.alpha = nn.Parameter(torch.tensor(0.1))
        self.register_buffer("svd_w", torch.zeros(d_in, self.n_pix), persistent=True)
        self.register_buffer("svd_b", torch.zeros(self.n_pix), persistent=True)
        self.register_buffer("svd_ready", torch.tensor(0, dtype=torch.int32), persistent=True)

    @torch.no_grad()
    def set_svd_anchor(self, w: torch.Tensor, b: torch.Tensor) -> None:
        self.svd_w.copy_(w)
        self.svd_b.copy_(b)
        self.svd_ready.fill_(1)

    def forward(self, z_bar: torch.Tensor, x_mean: torch.Tensor | None = None) -> torch.Tensor:
        """
        z_bar: (B, d)
        x_mean: optional (B, d) same space for linear anchor; if None use z_bar
        returns logits (B,1,H,W)
        """
        xin = x_mean if x_mean is not None else z_bar
        if int(self.svd_ready.item()) == 1:
            linear = xin @ self.svd_w + self.svd_b
        else:
            linear = torch.zeros(xin.size(0), self.n_pix, device=xin.device, dtype=xin.dtype)
        resid = self.refine(z_bar)
        logits = linear + self.alpha * resid
        return logits.view(-1, 1, self.crop_h, self.crop_w)


class Exp01V2BiEncoder(nn.Module):
    def __init__(self, cfg: Exp01V2Config):
        super().__init__()
        self.cfg = cfg
        self.brain = BrainEncoder(cfg)
        self.glyph = GlyphEncoder(d_out=cfg.d_trial, crop_h=cfg.crop_h, crop_w=cfg.crop_w)
        self.stroke = StrokeRefineHead(cfg.d_trial, cfg.crop_h, cfg.crop_w)
        self.trial_attn = nn.Linear(cfg.d_trial, 1)
        self.log_scale = nn.Parameter(torch.tensor(2.302585))  # ~log(10)

    def encode_trials(self, trials: torch.Tensor) -> torch.Tensor:
        """trials: (B, k, N, 50) → z_bar (B, d) L2-normalized."""
        b, k, n, t = trials.shape
        z = self.brain(trials.reshape(b * k, n, t)).view(b, k, -1)
        w = torch.softmax(self.trial_attn(z).squeeze(-1), dim=-1)  # (B,k)
        # variance-stabilized mean: (1/k) sum w_t z_t  then L2
        z_bar = (w.unsqueeze(-1) * z).sum(1) / max(k, 1)
        # mild 1/sqrt(k) scaling before renorm (matches T-noise)
        z_bar = z_bar / (k ** 0.5)
        return F.normalize(z_bar, dim=-1)

    def forward(
        self,
        trials: torch.Tensor,
        *,
        glyph_bank: torch.Tensor | None = None,
        fit_index: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z = self.encode_trials(trials)
        logits_crop = self.stroke(z)
        out: dict[str, torch.Tensor] = {"z": z, "logits_crop": logits_crop}
        if glyph_bank is not None:
            # glyph_bank: (G,1,H,W)
            v = self.glyph(glyph_bank)
            if fit_index is not None:
                v = v[fit_index]
            scale = self.log_scale.exp().clamp(1.0, 100.0)
            out["ret_logits"] = scale * (z @ v.t())
            out["v"] = v
        return out

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def soft_clip_z(z: torch.Tensor, c: float = 5.0) -> torch.Tensor:
    return c * torch.tanh(z / c)


def apply_train_augs(
    x: torch.Tensor,
    *,
    gain_lo: float = 0.85,
    gain_hi: float = 1.15,
    unit_drop_p: float = 0.15,
    shift_p: float = 0.25,
) -> torch.Tensor:
    """
    x: (B,k,N,T) already block-normalized.
    Gain jitter, unit dropout, ±1 bin temporal shift.
    """
    b, k, n, t = x.shape
    device = x.device
    gain = torch.empty(b, 1, n, 1, device=device).uniform_(gain_lo, gain_hi)
    x = x * gain
    if unit_drop_p > 0:
        keep = (torch.rand(b, 1, n, 1, device=device) > unit_drop_p).to(x.dtype)
        x = x * keep / max(1.0 - unit_drop_p, 1e-3)
    if shift_p > 0:
        do = torch.rand(b, device=device) < shift_p
        if bool(do.any()):
            shift = torch.randint(-1, 2, (b,), device=device)
            out = x.clone()
            for i in torch.where(do)[0].tolist():
                s = int(shift[i])
                if s != 0:
                    out[i] = torch.roll(x[i], shifts=s, dims=-1)
            x = out
    return soft_clip_z(x)
