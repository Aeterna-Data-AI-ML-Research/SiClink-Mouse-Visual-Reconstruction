"""Shared spatiotemporal Transformer encoder (>=300k trainable params)."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class SpikeSpatioTemporalEncoder(nn.Module):
    """Mouse-specific unit projection + session embed + shared Transformer → 256-D L2."""

    def __init__(
        self,
        n_units: int,
        n_bins: int = 25,
        n_sessions: int = 4,
        d_model: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        embed_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_units = n_units
        self.n_bins = n_bins
        self.d_model = d_model
        self.unit_proj = nn.Linear(n_units, d_model)
        self.time_embed = nn.Parameter(torch.zeros(1, n_bins, d_model))
        nn.init.normal_(self.time_embed, std=0.02)
        self.session_embed = nn.Embedding(n_sessions, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, embed_dim),
        )
        self.rate_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_units),
        )

    def encode(self, x: torch.Tensor, session_idx: torch.Tensor) -> torch.Tensor:
        """x: (B, U, T) log1p-z counts → (B, embed_dim) L2-normalized."""
        # (B, T, U)
        xt = x.transpose(1, 2)
        h = self.unit_proj(xt) + self.time_embed + self.session_embed(session_idx)[:, None, :]
        h = self.encoder(h)
        pooled = h.mean(dim=1)
        z = self.head(pooled)
        return F.normalize(z, dim=-1)

    def forward(self, x: torch.Tensor, session_idx: torch.Tensor) -> torch.Tensor:
        return self.encode(x, session_idx)

    def poisson_rates(self, x: torch.Tensor, session_idx: torch.Tensor) -> torch.Tensor:
        """Predict softplus rates per (unit, time) for masked Poisson pretraining."""
        xt = x.transpose(1, 2)
        h = self.unit_proj(xt) + self.time_embed + self.session_embed(session_idx)[:, None, :]
        h = self.encoder(h)
        # (B, T, U) → (B, U, T)
        return F.softplus(self.rate_head(h)).transpose(1, 2) + 1e-4


def count_trainable(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def build_mouse_encoder(n_units: int, **kwargs) -> SpikeSpatioTemporalEncoder:
    model = SpikeSpatioTemporalEncoder(n_units=n_units, **kwargs)
    n = count_trainable(model)
    if n < 300_000:
        # widen until gate clears
        d = kwargs.get("d_model", 128)
        while n < 300_000 and d < 256:
            d += 32
            model = SpikeSpatioTemporalEncoder(n_units=n_units, d_model=d, **{k: v for k, v in kwargs.items() if k != "d_model"})
            n = count_trainable(model)
    assert n >= 300_000, f"trainable params {n} < 300000"
    return model


def info_nce_full_gallery(
    query: torch.Tensor,
    gallery: torch.Tensor,
    labels: torch.Tensor,
    hard_idx: torch.Tensor | None = None,
    temperature: float = 0.07,
) -> torch.Tensor:
    """query (B,D), gallery (G,D), labels (B,) into gallery; optional hard indices (B,K)."""
    logits = (query @ gallery.T) / temperature
    if hard_idx is not None:
        # upweight hard negatives via logit margin (leave positives untouched)
        b = torch.arange(query.size(0), device=query.device)[:, None]
        logits[b, hard_idx] = logits[b, hard_idx] + 0.15
    return F.cross_entropy(logits, labels)
