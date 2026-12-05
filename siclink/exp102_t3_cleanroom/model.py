"""Spike tower + live visual prototype bank. Zero BatchNorm."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseTemporalBranch(nn.Module):
    def __init__(self, channels: int, k: int):
        super().__init__()
        pad = k // 2
        self.dw = nn.Conv1d(channels, channels, k, padding=pad, groups=channels, bias=False)
        self.pw = nn.Conv1d(channels, channels, 1, bias=False)
        self.gn = nn.GroupNorm(8, channels)
        self.act = nn.GELU()

    def forward(self, x):  # B,C,T
        return self.act(self.gn(self.pw(self.dw(x))))


class ResidualTemporalBlock(nn.Module):
    def __init__(self, channels: int, drop: float = 0.25):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 5, padding=2, bias=False)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, 5, padding=2, bias=False)
        self.gn2 = nn.GroupNorm(8, channels)
        self.drop = nn.Dropout(drop)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.act(self.gn1(self.conv1(x)))
        h = self.drop(h)
        h = self.gn2(self.conv2(h))
        return self.act(x + h)


class TemporalAttnPool(nn.Module):
    def __init__(self, channels: int, heads: int = 4, t_bins: int = 50):
        super().__init__()
        self.heads = heads
        self.pos = nn.Parameter(torch.zeros(1, channels, t_bins))
        nn.init.normal_(self.pos, std=0.02)
        self.q = nn.Linear(channels, channels)
        self.k = nn.Linear(channels, channels)
        self.v = nn.Linear(channels, channels)
        self.out = nn.Linear(channels, channels)

    def forward(self, x):  # B,C,T
        B, C, T = x.shape
        h = self.heads
        x = x + self.pos[:, :, :T]
        xt = x.transpose(1, 2)  # B,T,C
        q = self.q(xt.mean(1, keepdim=True))  # B,1,C query from global
        k = self.k(xt)
        v = self.v(xt)
        dh = C // h
        q = q.view(B, 1, h, dh).transpose(1, 2)  # B,h,1,dh
        k = k.view(B, T, h, dh).transpose(1, 2)
        v = v.view(B, T, h, dh).transpose(1, 2)
        att = torch.softmax((q @ k.transpose(-1, -2)) / math.sqrt(dh), dim=-1)
        out = (att @ v).transpose(1, 2).reshape(B, C)
        return self.out(out)


class SpikeTower(nn.Module):
    """Per-session read-in + multi-scale temporal trunk → L2 z∈R^256."""

    def __init__(self, n_units: int, n_sessions: int = 3, d_in: int = 128, d_model: int = 256):
        super().__init__()
        self.n_units = n_units
        self.d_in = d_in
        self.unit_drop = 0.15
        self.W_in = nn.ModuleList(
            [nn.Sequential(nn.Linear(n_units, d_in), nn.LayerNorm(d_in), nn.GELU()) for _ in range(n_sessions)]
        )
        # after read-in: B,d_in,T — branches expect channels=d_in
        self.branches = nn.ModuleList([DepthwiseTemporalBranch(d_in, k) for k in (3, 7, 15, 25)])
        self.fuse = nn.Sequential(
            nn.Conv1d(d_in * 4, d_model, 1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        self.res1 = ResidualTemporalBlock(d_model, 0.25)
        self.res2 = ResidualTemporalBlock(d_model, 0.25)
        self.pool = TemporalAttnPool(d_model, heads=4, t_bins=50)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, x, session_id: torch.Tensor):
        """x: B,U,T ; session_id: B long in {0,1,2}."""
        # feature-channel dropout across units before W_in
        if self.training and self.unit_drop > 0:
            mask = x.new_empty(x.shape[0], x.shape[1], 1).bernoulli_(1 - self.unit_drop)
            x = x * mask / (1 - self.unit_drop)
        # per-session projection: apply each W_in and gather
        # x: B,U,T → for Linear on units: treat as B,T,U
        xt = x.transpose(1, 2)  # B,T,U
        h = xt.new_zeros(xt.shape[0], xt.shape[1], self.d_in)
        for s, layer in enumerate(self.W_in):
            m = session_id == s
            if bool(m.any()):
                h[m] = layer(xt[m])
        h = h.transpose(1, 2)  # B,d_in,T
        br = torch.cat([b(h) for b in self.branches], 1)
        h = self.fuse(br)
        h = self.res1(h)
        h = self.res2(h)
        z = self.mlp(self.pool(h))
        return F.normalize(z, dim=-1)


class LivePrototypeBank(nn.Module):
    def __init__(self, V_glyph: torch.Tensor, n_glyphs: int = 2408, d: int = 256):
        super().__init__()
        Fv = V_glyph.shape[1]
        self.register_buffer("V", V_glyph.float())
        self.mlp_vis = nn.Sequential(
            nn.Linear(Fv, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.delta = nn.Parameter(torch.zeros(n_glyphs, d))
        nn.init.normal_(self.delta, std=0.01)
        self.log_scale = nn.Parameter(torch.tensor(math.log(14.0)))

    def prototypes(self) -> torch.Tensor:
        return F.normalize(self.mlp_vis(self.V) + self.delta, dim=-1)

    def logits(self, z: torch.Tensor) -> torch.Tensor:
        W = self.prototypes()
        scale = self.log_scale.exp().clamp(5.0, 30.0)
        return (z @ W.T) * scale


class CleanRoomT3(nn.Module):
    def __init__(self, n_units: int, V_glyph: torch.Tensor):
        super().__init__()
        self.tower = SpikeTower(n_units)
        self.bank = LivePrototypeBank(V_glyph)

    def forward(self, x, session_id):
        z = self.tower(x, session_id)
        return self.bank.logits(z)

    def param_groups(self, wd=1e-2, wd_delta=5e-2):
        delta_ids = {id(self.bank.delta)}
        decay, no_delta = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if id(p) in delta_ids:
                continue
            decay.append(p)
        return [
            {"params": decay, "weight_decay": wd},
            {"params": [self.bank.delta], "weight_decay": wd_delta},
        ]
