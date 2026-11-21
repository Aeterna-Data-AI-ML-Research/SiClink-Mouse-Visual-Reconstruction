"""exp01: per-mouse encoder + FiLM session + dual heads (pixels + contrastive)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Exp01Config:
    in_dim: int  # compact feature width (mouse-specific)
    n_sessions: int = 5
    d_model: int = 256
    d_proj: int = 128
    n_glyphs: int = 2748
    dropout: float = 0.1


class Exp01Encoder(nn.Module):
    """Inductive multi-task encoder for one mouse (instantiate twice: 134 / 78 units)."""

    def __init__(self, cfg: Exp01Config):
        super().__init__()
        self.cfg = cfg
        self.in_dim = cfg.in_dim

        self.stem = nn.Sequential(
            nn.Linear(cfg.in_dim + 1, cfg.d_model),  # +1 for logT
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
        )
        self.session_emb = nn.Embedding(cfg.n_sessions, cfg.d_model)
        self.film = nn.Linear(cfg.d_model, 2 * cfg.d_model)

        self.trunk = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
        )

        # Pixel head → 64x64 logits
        self.pixel_head = nn.Sequential(
            nn.Linear(cfg.d_model, 512),
            nn.GELU(),
            nn.Linear(512, 64 * 64),
        )
        # Contrastive / retrieval projection
        self.proj = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_proj),
        )
        self.glyph_emb = nn.Embedding(cfg.n_glyphs, cfg.d_proj)

    def forward(
        self,
        x: torch.Tensor,
        *,
        session_id: torch.Tensor,
        log_t: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        x: (B, F) compact features already block-zscored
        session_id: (B,) in 0..n_sessions-1
        log_t: (B, 1) log(T)
        """
        h = self.stem(torch.cat([x, log_t], dim=-1))
        s = self.session_emb(session_id)
        gamma, beta = self.film(s).chunk(2, dim=-1)
        h = gamma * h + beta
        h = self.trunk(h) + h
        logits = self.pixel_head(h).view(-1, 1, 64, 64)
        z = F.normalize(self.proj(h), dim=-1)
        return {"logits": logits, "z": z, "h": h}

    def glyph_prototypes(self) -> torch.Tensor:
        return F.normalize(self.glyph_emb.weight, dim=-1)


def dice_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """targets in {0,1}, logits raw."""
    p = torch.sigmoid(logits)
    t = targets
    num = 2 * (p * t).sum(dim=(1, 2, 3))
    den = (p + t).sum(dim=(1, 2, 3)) + eps
    return 1.0 - (num / den).mean()


def info_nce(z: torch.Tensor, glyph_ids: torch.Tensor, prototypes: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """z (B,D) normalized; prototypes (G,D) normalized; glyph_ids (B,)."""
    logits = (z @ prototypes.t()) / temperature
    return F.cross_entropy(logits, glyph_ids)
