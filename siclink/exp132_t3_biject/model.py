"""BijectionBilinearMetric + 5-step differentiable log-Sinkhorn bijection loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def assert_no_batchnorm(m: nn.Module) -> None:
    assert not any(isinstance(x, nn.modules.batchnorm._BatchNorm) for x in m.modules()), (
        "BatchNorm forbidden in EXP132"
    )


class BottleneckEnc(nn.Module):
    """Linear(in→bn)→LN→GELU→Dropout→Residual(bn→hidden→bn)→Linear(bn→d)→L2Norm."""

    def __init__(self, in_dim: int, d: int = 256, bottleneck: int = 64, hidden: int = 384, drop: float = 0.35):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            nn.Dropout(drop),
        )
        self.res = nn.Sequential(
            nn.Linear(bottleneck, hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden, bottleneck),
        )
        self.out = nn.Linear(bottleneck, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.res(h)
        z = self.out(h)
        return F.normalize(z, dim=-1)


class BijectionBilinearMetric(nn.Module):
    """
    QueryEnc(Y_q) / ProtoEnc([emp,krr]) cosine metric + learnable whitened skip bilinear.
    g_mix = σ(α)*emp + (1-σ(α))*krr  (per-channel gate via broadcast scalar α + residual).
    """

    def __init__(self, dy: int, d: int = 256, bottleneck: int = 64, hidden: int = 384, drop: float = 0.35):
        super().__init__()
        self.dy = int(dy)
        self.d = int(d)
        self.query_enc = BottleneckEnc(dy, d=d, bottleneck=bottleneck, hidden=hidden, drop=drop)
        self.proto_enc = BottleneckEnc(2 * dy, d=d, bottleneck=bottleneck, hidden=hidden, drop=drop)
        # per-dim gate: α in R^{dy} so network learns neural-vs-visual precision weighting
        self.alpha = nn.Parameter(torch.zeros(dy))
        self.res_gate = nn.Parameter(torch.tensor(0.1))
        self.log_scale = nn.Parameter(torch.tensor(2.5))  # ~exp(2.5)≈12
        self.w_skip = nn.Parameter(torch.tensor(1.0))
        assert_no_batchnorm(self)
        n = count_params(self)
        assert n <= 450_000, f"params={n} > 450000"

    def mix_gallery(self, emp: torch.Tensor, krr: torch.Tensor) -> torch.Tensor:
        a = torch.sigmoid(self.alpha)[None, :]
        mix = a * emp + (1.0 - a) * krr
        # residual branch: small learned residual toward emp-krr diff
        mix = mix + torch.tanh(self.res_gate) * (emp - krr)
        return mix

    def encode(self, q: torch.Tensor, emp: torch.Tensor, krr: torch.Tensor, W: torch.Tensor):
        """
        q,emp,krr: (G,Dy) standardized Y9; W: (Dy,Dy) Σ^{-1/2}.
        Returns z_q, z_g, z_q_base, z_g_base (all L2-normalized).
        """
        g_mix = self.mix_gallery(emp, krr)
        z_q = self.query_enc(q)
        z_g = self.proto_enc(torch.cat([emp, krr], dim=-1))
        # whitened skip bases
        qw = q @ W
        gw = g_mix @ W
        z_q_base = F.normalize(qw, dim=-1)
        z_g_base = F.normalize(gw, dim=-1)
        return z_q, z_g, z_q_base, z_g_base

    def score(
        self,
        q: torch.Tensor,
        emp: torch.Tensor,
        krr: torch.Tensor,
        W: torch.Tensor,
    ) -> torch.Tensor:
        z_q, z_g, z_qb, z_gb = self.encode(q, emp, krr, W)
        scale = torch.exp(torch.clamp(self.log_scale, max=torch.log(torch.tensor(40.0, device=q.device))))
        S = (z_q @ z_g.T) * scale + self.w_skip * (z_qb @ z_gb.T)
        return S

    def forward(self, q, emp, krr, W):
        return self.score(q, emp, krr, W)


def double_center(S: torch.Tensor) -> torch.Tensor:
    return S - S.mean(1, keepdim=True) - S.mean(0, keepdim=True)


def log_sinkhorn(S_dc: torch.Tensor, n_iter: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    """
    5-step differentiable log-Sinkhorn.
    Returns (log_P_row, log_P_col) — each normalized on the stated axis.
    """
    log_P = S_dc
    for _ in range(n_iter):
        log_P = log_P - torch.logsumexp(log_P, dim=1, keepdim=True)
        log_P = log_P - torch.logsumexp(log_P, dim=0, keepdim=True)
    log_P_row = log_P - torch.logsumexp(log_P, dim=1, keepdim=True)
    log_P_col = log_P - torch.logsumexp(log_P, dim=0, keepdim=True)
    return log_P_row, log_P_col


def bijection_loss(
    S: torch.Tensor,
    Q_soft: torch.Tensor | None = None,
    soft_w: float = 0.15,
) -> torch.Tensor:
    """Symmetric bijection CE on diag(log_P) + optional off-diag soft OCF target."""
    S_dc = double_center(S)
    log_P_row, log_P_col = log_sinkhorn(S_dc, n_iter=5)
    L_biject = 0.5 * (-log_P_row.diag().mean() - log_P_col.diag().mean())
    if Q_soft is not None:
        # KL(Q || P_row) on off-diag mass only; Q.diag==0 asserted by caller
        L_soft = -(Q_soft * log_P_row).sum(1).mean()
        return L_biject + soft_w * L_soft
    return L_biject


def row_ce_loss(S: torch.Tensor) -> torch.Tensor:
    """Ctrl_Uncentered_RowCE: standard row-only CE, NO double-center, NO Sinkhorn."""
    G = S.shape[0]
    return F.cross_entropy(S, torch.arange(G, device=S.device))


def unit_dropout_bins(x: torch.Tensor, U: int, T: int, p: float, rng: torch.Generator | None = None) -> torch.Tensor:
    """Zero all T bins of dropped units (structured whole-unit dropout). x:(G,U*T)."""
    if p <= 0:
        return x
    G, D = x.shape
    assert D == U * T, (D, U, T)
    # bernoulli keep mask per unit
    keep = (torch.rand(G, U, device=x.device, generator=rng) > p).to(x.dtype)
    mask = keep.unsqueeze(-1).expand(G, U, T).reshape(G, D)
    return x * mask
