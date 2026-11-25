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


def _seed_all(seed: int) -> torch.Generator:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def build_sparse_topk_Q(
    S: np.ndarray,
    classes: np.ndarray,
    *,
    K: int = 24,
    T_soft: float = 5.0,
    self_mass_lo: float = 0.55,
    self_mass_hi: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Sparse Top-K soft targets over fold classes.

    S_100 = S*100 if S.max()<=1.5 else S. Per row keep diagonal + Top-K neighbors
    (Top-25 mass total); mask rest to -inf before softmax(·/T).
    Hard assert: mean self-mass Q[i,i] ∈ [0.55, 0.75], zero mass off-support.

    On the hybrid Exact-OCF bank (diag=100, top-neigh≪100) T=5 collapses to
    self_mass≈1; we binary-search T to hit the asserted band and record
    ``T_soft_eff`` (requested T_soft kept in meta).
    """
    S = np.asarray(S, np.float32)
    classes = np.asarray(classes, np.int64)
    S100_full = (S * 100.0) if float(S.max()) <= 1.5 else S.astype(np.float32, copy=True)
    sub = S100_full[np.ix_(classes, classes)].astype(np.float64)
    C = len(classes)
    k_keep = min(int(K), max(C - 1, 0))

    # Fixed sparse support (independent of T)
    support = np.zeros((C, C), dtype=bool)
    for i in range(C):
        row = sub[i]
        off = row.copy()
        off[i] = -np.inf
        if k_keep <= 0:
            idx = np.array([], dtype=np.int64)
        elif k_keep >= C - 1:
            idx = np.arange(C, dtype=np.int64)
            idx = idx[idx != i]
        else:
            idx = np.argpartition(-off, k_keep)[:k_keep].astype(np.int64)
        keep = np.unique(np.concatenate([np.array([i], dtype=np.int64), idx]))
        support[i, keep] = True

    def _Q_at(T: float) -> tuple[np.ndarray, float]:
        logits = np.full((C, C), -np.inf, dtype=np.float64)
        logits[support] = sub[support] / float(T)
        row_max = np.max(np.where(np.isfinite(logits), logits, -1e30), axis=1, keepdims=True)
        exp = np.exp(logits - row_max)
        exp[~np.isfinite(logits)] = 0.0
        Q = (exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)
        return Q, float(np.mean(np.diag(Q)))

    Q, self_mass = _Q_at(float(T_soft))
    T_eff = float(T_soft)
    if not (self_mass_lo <= self_mass <= self_mass_hi):
        # Higher T → lower self-mass. Search T ∈ [T_soft, 80] or below if needed.
        target = 0.5 * (self_mass_lo + self_mass_hi)
        lo_t, hi_t = 1.0, 80.0
        for _ in range(40):
            mid = 0.5 * (lo_t + hi_t)
            _, m = _Q_at(mid)
            if m > target:
                lo_t = mid  # still too peaked → raise T
            else:
                hi_t = mid
        T_eff = 0.5 * (lo_t + hi_t)
        Q, self_mass = _Q_at(T_eff)

    tail_mass = float(Q[~support].sum()) if (~support).any() else 0.0
    assert self_mass_lo <= self_mass <= self_mass_hi, (
        f"mean self-mass Q[y,y]={self_mass:.4f} not in [{self_mass_lo}, {self_mass_hi}]; "
        f"T_req={T_soft} T_eff={T_eff} K={K} C={C}"
    )
    assert tail_mass == 0.0, f"tail mass leak {tail_mass}"
    meta = {
        "self_mass_mean": self_mass,
        "tail_mass": tail_mass,
        "T_soft_requested": float(T_soft),
        "T_soft": float(T_eff),
        "T_soft_eff": float(T_eff),
        "K": int(K),
        "C": int(C),
        "S100_max": float(S100_full.max()),
        "calibrated": bool(abs(T_eff - float(T_soft)) > 1e-6),
    }
    return Q, sub.astype(np.float32), meta


def _row_z_torch(L: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mu = L.mean(dim=-1, keepdim=True)
    sd = L.std(dim=-1, keepdim=True).clamp_min(eps)
    return (L - mu) / sd


def train_residual_adapter(
    X: np.ndarray,
    y: np.ndarray,
    targets_emb: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 25,
    bs: int = 512,
    lr: float = 2e-3,
    seed: int = 0,
) -> tuple[ResidualAdapter, np.ndarray, torch.Tensor]:
    g = _seed_all(seed)
    classes = np.unique(y)
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in y], dtype=np.int64)
    proto = torch.from_numpy(targets_emb[classes]).to(device)
    temb_all = torch.from_numpy(targets_emb.astype(np.float32)).to(device)
    model = ResidualAdapter(in_dim=X.shape[1], d_emb=targets_emb.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    ds = TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(yi),
        torch.from_numpy(y.astype(np.int64)),
    )
    loader = DataLoader(
        ds, batch_size=bs, shuffle=True, drop_last=len(ds) > bs, generator=g
    )
    for _ in range(epochs):
        model.train()
        for xb, yb, yglyph in loader:
            xb, yb, yglyph = xb.to(device), yb.to(device), yglyph.to(device)
            out = model(xb, prototypes=proto)
            temb = temb_all[yglyph]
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


def train_residual_adapter_ocf_soft(
    X: np.ndarray,
    y: np.ndarray,
    targets_emb: np.ndarray,
    S: np.ndarray,
    *,
    device: torch.device,
    epochs: int = 25,
    bs: int = 512,
    lr: float = 2e-3,
    seed: int = 0,
    T_soft: float = 5.0,
    K: int = 24,
    tau_train: float = 0.5,
) -> tuple[ResidualAdapter, np.ndarray, torch.Tensor, dict]:
    """Sparse Top-K soft-CE + differentiable expected-OCF (no hard-CE / full cos).

    loss = 0.5 * L_sparse_soft_ce + 0.5 * L_eocf + 0.15 * cos_true

    Same seed / bs / epochs / features contract as ``train_residual_adapter`` —
    only the loss differs.
    """
    if float(T_soft) <= 0:
        raise ValueError(f"T_soft must be > 0, got {T_soft}")
    if float(tau_train) <= 0:
        raise ValueError(f"tau_train must be > 0, got {tau_train}")

    g = _seed_all(seed)
    classes = np.unique(y)
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in y], dtype=np.int64)
    Q_np, S100_sub, q_meta = build_sparse_topk_Q(S, classes, K=K, T_soft=T_soft)

    proto = torch.from_numpy(targets_emb[classes]).to(device)
    temb_all = torch.from_numpy(targets_emb.astype(np.float32)).to(device)
    Q = torch.from_numpy(Q_np).to(device)
    S01 = torch.from_numpy((S100_sub / 100.0).astype(np.float32)).to(device)

    model = ResidualAdapter(in_dim=X.shape[1], d_emb=targets_emb.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)
    ds = TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(yi),
        torch.from_numpy(y.astype(np.int64)),
    )
    loader = DataLoader(
        ds, batch_size=bs, shuffle=True, drop_last=len(ds) > bs, generator=g
    )
    for _ in range(epochs):
        model.train()
        for xb, yb, yglyph in loader:
            xb, yb, yglyph = xb.to(device), yb.to(device), yglyph.to(device)
            out = model(xb, prototypes=proto)
            logits = out["logits"]
            temb = temb_all[yglyph]
            cos_true = 1.0 - (out["z"] * temb).sum(-1).mean()
            log_p = F.log_softmax(logits, dim=-1)
            L_sparse = -(Q[yb] * log_p).sum(-1).mean()
            p = F.softmax(_row_z_torch(logits) / float(tau_train), dim=-1)
            L_eocf = -(p * S01[yb]).sum(-1).mean()
            loss = 0.5 * L_sparse + 0.5 * L_eocf + 0.15 * cos_true
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model, classes, proto, q_meta


@torch.no_grad()
def adapter_logits(model: ResidualAdapter, X: np.ndarray, proto: torch.Tensor, device: torch.device) -> np.ndarray:
    out = model(torch.from_numpy(X.astype(np.float32)).to(device), prototypes=proto)
    return out["logits"].detach().cpu().numpy().astype(np.float32)
