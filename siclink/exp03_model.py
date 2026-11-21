"""exp03 3-view inductive models (rankgauss residual + clipped-z residual + LDA)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


class ResidualAdapter(nn.Module):
    def __init__(self, in_dim: int, d_emb: int = 384, hidden: int = 512, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_emb, bias=False)
        self.b1 = nn.Sequential(nn.Linear(d_emb, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_emb))
        self.g1 = nn.Linear(d_emb, d_emb)
        self.b2 = nn.Sequential(nn.Linear(d_emb, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d_emb))
        self.g2 = nn.Linear(d_emb, d_emb)
        self.log_scale = nn.Parameter(torch.tensor(2.3))

    def forward(self, x, prototypes=None):
        h0 = self.proj(x)
        h = h0 + torch.sigmoid(self.g1(h0)) * self.b1(h0)
        h = h + torch.sigmoid(self.g2(h)) * self.b2(h)
        z = F.normalize(h, dim=-1)
        out = {"z": z}
        if prototypes is not None:
            scale = self.log_scale.exp().clamp(1, 50)
            out["logits"] = scale * (z @ prototypes.t())
        return out


def soft_clip_np(x: np.ndarray, c: float = 5.0) -> np.ndarray:
    return (c * np.tanh(x / c)).astype(np.float32)


def train_residual_adapter(
    X: np.ndarray,
    y: np.ndarray,
    targets_emb: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 25,
    bs: int = 512,
    lr: float = 2e-3,
) -> tuple[ResidualAdapter, np.ndarray, torch.Tensor]:
    classes = np.unique(y)
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in y], dtype=np.int64)
    proto = torch.from_numpy(targets_emb[classes]).to(device)
    model = ResidualAdapter(in_dim=X.shape[1], d_emb=targets_emb.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    ds = TensorDataset(torch.from_numpy(X.astype(np.float32)), torch.from_numpy(yi), torch.from_numpy(y.astype(np.int64)))
    loader = DataLoader(ds, batch_size=bs, shuffle=True, drop_last=len(ds) > bs)
    for _ in range(epochs):
        model.train()
        for xb, yb, yglyph in loader:
            xb, yb, yglyph = xb.to(device), yb.to(device), yglyph.to(device)
            out = model(xb, prototypes=proto)
            temb = torch.from_numpy(targets_emb).to(device)[yglyph]
            cos = 1.0 - (out["z"] * temb).sum(-1).mean()
            ce = F.cross_entropy(out["logits"], yb, label_smoothing=0.05)
            loss = cos + ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model, classes, proto


@torch.no_grad()
def adapter_logits(model: ResidualAdapter, X: np.ndarray, proto: torch.Tensor, device: torch.device) -> np.ndarray:
    out = model(torch.from_numpy(X.astype(np.float32)).to(device), prototypes=proto)
    return out["logits"].detach().cpu().numpy().astype(np.float32)
