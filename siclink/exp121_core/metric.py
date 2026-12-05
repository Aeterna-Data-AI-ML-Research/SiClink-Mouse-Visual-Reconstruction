"""Residual-boosted full-bank metric encoder (zero BatchNorm; LayerNorm + SiLU residual MLP; whole-neuron dropout)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Res(nn.Module):
    def __init__(self, w, p=0.1):
        super().__init__()
        self.n1, self.l1, self.n2, self.l2, self.do = nn.LayerNorm(w), nn.Linear(w, w), nn.LayerNorm(w), nn.Linear(w, w), nn.Dropout(p)

    def forward(self, x):
        h = self.l1(F.silu(self.n1(x)))
        return x + self.l2(self.do(F.silu(self.n2(h))))


class Tower(nn.Module):
    def __init__(self, U, feats=10, width=512, out=128, p_unit=0.25, gain_sd=0.0, p_res=0.1):
        super().__init__()
        self.U, self.Fd, self.p, self.gain_sd = U, feats, p_unit, gain_sd
        self.inp = nn.Linear(U * feats, width)
        self.b1, self.b2 = Res(width, p_res), Res(width, p_res)
        self.norm, self.out = nn.LayerNorm(width), nn.Linear(width, out)

    def forward(self, x, drop=False):
        if drop and self.training:
            x = x.view(-1, self.U, self.Fd)
            if self.gain_sd > 0:  # multiplicative per-unit gain jitter exp(N(0, sd²))
                x = x * torch.exp(self.gain_sd * torch.randn(x.shape[0], self.U, 1, device=x.device))
            if self.p > 0:  # whole-neuron dropout: all 10 features of a unit vanish together
                x = x * (torch.rand(x.shape[0], self.U, 1, device=x.device) > self.p).float() / (1 - self.p)
            x = x.reshape(x.shape[0], -1)
        return self.out(F.silu(self.norm(self.b2(self.b1(self.inp(x))))))


class Metric(nn.Module):
    def __init__(self, U, p_unit=0.25, gain_sd=0.0, width=512, p_res=0.1):
        super().__init__()
        self.q = Tower(U, p_unit=p_unit, gain_sd=gain_sd, width=width, p_res=p_res)
        self.p = Tower(U, p_unit=0.0, width=width, p_res=p_res)
        self.visual = nn.Linear(256, 128, bias=False)  # 16×16 ink map of the glyph (image-side prior, as exp69)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(2.0)))  # learnable calibration 1/τ_b of the fixed base
        assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in self.modules())


    def qe(self, q, drop=False):
        return F.normalize(self.q(q, drop), dim=-1)

    def pe(self, P, ink):
        return F.normalize(self.p(P) + self.visual(ink), dim=-1)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def core_step(net, q, g, P, AP, bias, A, p_loo, ink, nb_idx, nb_t):
    """One residual-boosted, bidirectional, full-bank (2,408-way) step. q:(B,D) single trials (or day means), g:(B,)
    distinct glyph ids, P:(2408,D) KRR prototype bank, p_loo:(B,D) leave-query-out prototype of the true glyph."""
    ar = torch.arange(len(g), device=q.device)
    Lg = q @ AP.T - bias                                       # closed-form Σ⁻¹ LDA base over the full bank
    Ap = p_loo @ A
    Lg[ar, g] = (q * Ap).sum(1) - 0.5 * (p_loo * Ap).sum(1)    # true-class entry uses the LOO prototype
    Lz = (Lg - Lg.mean(1, keepdim=True)) / Lg.std(1, keepdim=True)
    qv, pv, pl = net.qe(q, drop=True), net.pe(P, ink), net.pe(p_loo, ink[g])
    S = qv @ pv.T
    S[ar, g] = (qv * pl).sum(1)                                # full-bank cosine with LOO true-class prototype
    S = net.log_scale.exp().clamp(max=40.0) * S
    boosted = net.log_kappa.exp() * Lz.detach() + S            # L_base/τ_b (τ_b learnt scalar) + residual metric
    l_row = F.cross_entropy(boosted, g)                        # query → 2,408 glyphs
    l_col = F.cross_entropy(boosted[:, g].T, ar)               # glyph → queries (bidirectional)
    l_sa = 0.5 * (F.cross_entropy(S, g) + F.cross_entropy(S[:, g].T, ar))   # keeps qv@pv.T a true standalone metric
    l_ocf = -(nb_t[g] * F.log_softmax(boosted, 1).gather(1, nb_idx[g])).sum(1).mean()  # OCF-soft Top-32 neighbours
    return 0.5 * (l_row + l_col) + 0.5 * l_sa + 0.20 * l_ocf


def lda_precision(X_list):
    """Pooled within-glyph (per-session) residual Σ⁻¹ from train trials only. X_list: [(G,R,D)]."""
    res = []
    for x in X_list:
        R = x.shape[1]
        res.append(((x - x.mean(1, keepdims=True)) * math.sqrt(R / (R - 1))).reshape(-1, x.shape[-1]))
    res = np.concatenate(res).astype(np.float64)
    C = res.T @ res / len(res)
    C = 0.6 * C + 0.4 * np.diag(np.diag(C)) + 0.03 * np.mean(np.diag(C)) * np.eye(len(C))
    return np.linalg.inv(C).astype(np.float32)


def neighbour_targets(Uc: np.ndarray, k=32, temp=10.0):
    """Top-k OCF neighbours of each true glyph g (column of U[pred, truth]) → soft target weights."""
    col = torch.from_numpy(np.ascontiguousarray(Uc.T))  # [truth, pred]
    val, idx = col.topk(k, dim=1)
    return idx.to(DEV), torch.softmax(val / temp, 1).to(DEV)
