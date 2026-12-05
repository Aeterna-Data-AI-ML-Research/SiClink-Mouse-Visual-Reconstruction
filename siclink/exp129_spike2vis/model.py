"""SpikeEncoder + VisualEncoder bi-encoder (≤500k params, ZERO BatchNorm)."""
from __future__ import annotations

import torch
from torch import nn


class SpikeEncoder(nn.Module):
    """Per-mouse depthwise-temporal encoder: (B,U,23) → L2 (B,256)."""

    def __init__(self, n_units: int, emb: int = 256, mid: int = 96, pool: int = 2):
        super().__init__()
        self.n_units = int(n_units)
        self.in_ln = nn.LayerNorm(n_units * 23)
        self.dw = nn.Conv1d(n_units, n_units, kernel_size=5, padding=2, groups=n_units)
        self.pw = nn.Conv1d(n_units, mid, kernel_size=1)
        self.ln1 = nn.LayerNorm(mid)
        self.mid = nn.Conv1d(mid, mid, kernel_size=3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(pool)
        flat = mid * pool
        self.drop = nn.Dropout(0.30)
        self.fc1 = nn.Linear(flat, emb)
        self.ln2 = nn.LayerNorm(emb)
        self.fc2 = nn.Linear(emb, emb)

    def forward(self, x: torch.Tensor, *, augment: bool = False) -> torch.Tensor:
        # x: (B, U, 23)
        B, U, T = x.shape
        assert U == self.n_units and T == 23
        h = self.in_ln(x.reshape(B, -1)).reshape(B, U, T)
        if augment and self.training:
            # structured unit dropout
            keep = (torch.rand(B, U, 1, device=x.device) > 0.25).float()
            h = h * keep
            gain = torch.exp(torch.randn(B, U, 1, device=x.device) * 0.25)
            h = h * gain
            h = h + torch.randn_like(h) * 0.10
        h = torch.nn.functional.gelu(self.dw(h))
        h = self.pw(h)  # (B, mid, 23)
        h = torch.nn.functional.gelu(self.ln1(h.transpose(1, 2)).transpose(1, 2))
        h = torch.nn.functional.gelu(self.mid(h))
        h = self.pool(h).reshape(B, -1)
        h = self.drop(h)
        h = torch.nn.functional.gelu(self.ln2(self.fc1(h)))
        h = self.fc2(h)
        return torch.nn.functional.normalize(h, dim=-1)


class VisualEncoder(nn.Module):
    """PCA-128 → L2 (B,256)."""

    def __init__(self, emb: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, emb),
            nn.LayerNorm(emb),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(emb, emb),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.net(f), dim=-1)


class AuxHead(nn.Module):
    def __init__(self, emb: int = 256):
        super().__init__()
        self.fc = nn.Linear(emb, 128)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z)


class BiEncoder(nn.Module):
    def __init__(self, u_m1: int = 134, u_m2: int = 78):
        super().__init__()
        self.spike_m1 = SpikeEncoder(u_m1)
        self.spike_m2 = SpikeEncoder(u_m2)
        self.visual = VisualEncoder()
        self.aux = AuxHead()
        self.log_scale = nn.Parameter(torch.tensor(2.0))  # softplus-ish via clamp exp

    def spike_encode(self, x: torch.Tensor, mouse: str, *, augment: bool = False) -> torch.Tensor:
        enc = self.spike_m1 if mouse == "mice1" else self.spike_m2
        return enc(x, augment=augment)

    def forward_scores(self, z_spike: torch.Tensor, v_bank: torch.Tensor) -> torch.Tensor:
        scale = torch.exp(torch.clamp(self.log_scale, max=torch.log(torch.tensor(40.0, device=z_spike.device))))
        return (z_spike @ v_bank.T) * scale


def count_params(model: nn.Module) -> dict[str, int]:
    def n(m):
        return sum(p.numel() for p in m.parameters())

    assert isinstance(model, BiEncoder)
    out = dict(
        m1_spike=n(model.spike_m1),
        m2_spike=n(model.spike_m2),
        visual=n(model.visual),
        aux=n(model.aux),
        log_scale=1,
    )
    out["total"] = sum(out.values())
    return out


def assert_no_batchnorm(model: nn.Module) -> None:
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in model.modules())
