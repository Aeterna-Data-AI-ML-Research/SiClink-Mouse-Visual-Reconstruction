#!/usr/bin/env python3
"""Engine 2: Spike-CLIP dual encoder on 5 ms (134,50) tensors (mice1 Fold-0).

ALLOW_KAGGLE_SUBMIT=False.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

N_UNITS, T_BINS, EMB = 134, 50, 256


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


class DWConv1dBlock(nn.Module):
    def __init__(self, channels: int, k: int):
        super().__init__()
        pad = k // 2
        self.dw = nn.Conv1d(channels, channels, k, padding=pad, groups=channels, bias=False)
        self.pw = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm = nn.GroupNorm(1, channels)
        self.act = nn.GELU()

    def forward(self, x):
        return x + self.act(self.norm(self.pw(self.dw(x))))


class BrainEncoder(nn.Module):
    """(B,134,50) → L2 256-D. Multi-scale DW-ConvNeXt + temporal Transformer."""

    def __init__(self, n_units: int = N_UNITS, t_bins: int = T_BINS, emb: int = EMB):
        super().__init__()
        self.n_units = n_units
        c = 96
        self.in_proj = nn.Conv1d(n_units, c, 1, bias=False)
        self.ms = nn.ModuleList([DWConv1dBlock(c, k) for k in (3, 7, 15)])
        self.fuse = nn.Conv1d(c * 3, c, 1, bias=False)
        # downsample time 50 → 10
        self.pool = nn.Sequential(
            nn.Conv1d(c, c, kernel_size=5, stride=5, padding=0, bias=False),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=c, nhead=4, dim_feedforward=c * 4, batch_first=True, activation="gelu", dropout=0.1
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.Linear(c, emb * 2),
            nn.GELU(),
            nn.Linear(emb * 2, emb),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,U,T)
        h = self.in_proj(x)
        ms = [blk(h) for blk in self.ms]
        h = self.fuse(torch.cat(ms, dim=1))
        h = self.pool(h)  # (B,C,10)
        tok = h.transpose(1, 2)  # (B,10,C)
        tok = self.tr(tok)
        g = tok.mean(dim=1)
        z = self.head(g)
        return F.normalize(z, dim=-1)


class ConvNeXtBlock2d(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c, bias=False)
        self.norm = nn.GroupNorm(1, c)
        self.pw1 = nn.Conv2d(c, c * 4, 1)
        self.pw2 = nn.Conv2d(c * 4, c, 1)
        self.act = nn.GELU()

    def forward(self, x):
        h = self.dw(x)
        h = self.norm(h)
        h = self.pw2(self.act(self.pw1(h)))
        return x + h


class ImageEncoder(nn.Module):
    """(B,1,64,64) → L2 256-D ConvNeXt-ish ResNet."""

    def __init__(self, emb: int = EMB):
        super().__init__()
        dims = [64, 128, 256, 256]
        self.stem = nn.Sequential(
            nn.Conv2d(1, dims[0], 4, stride=2, padding=1, bias=False),  # 32
            nn.GELU(),
        )
        stages = []
        for i in range(4):
            c_in = dims[i]
            c_out = dims[min(i + 1, 3)] if i < 3 else dims[3]
            block = nn.Sequential(
                ConvNeXtBlock2d(c_in),
                ConvNeXtBlock2d(c_in),
                nn.Conv2d(c_in, c_out, 2, stride=2, bias=False) if i < 3 else nn.Identity(),
            )
            stages.append(block)
        self.stages = nn.ModuleList(stages)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dims[3], emb),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for s in self.stages:
            h = s(h)
        z = self.head(h)
        return F.normalize(z, dim=-1)


class SpikeCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.brain = BrainEncoder()
        self.img = ImageEncoder()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_brain(self, x):
        return self.brain(x)

    def encode_img(self, x):
        return self.img(x)


@dataclass
class Engine2Data:
    X_tr: np.ndarray  # (2408,9,134,50) float16
    I_tr: np.ndarray  # (2408,1,64,64) float32
    y_ids: np.ndarray  # (2408,) global glyph ids
    X_s2: np.ndarray  # (2408,4,134,50)
    y_s2: np.ndarray
    n_s2: np.ndarray
    X_s3: np.ndarray  # (7224,134,50)
    y_s3: np.ndarray
    # flat whitened-style features for exp03 fuse (mean over time → U*T or U)
    # use (N,134*50) flattened RankGauss cubes for residual adapter
    X_tr_flat_reps: np.ndarray  # (2408,9,6700) float16


def load_mice1_fold0_engine2(root, pictures: np.ndarray) -> Engine2Data:
    from siclink.features import count_matrix
    from siclink.validation import build_fold_protocol
    from siclink.whitened_features import rank_gauss_block

    proto = build_fold_protocol(root, fold=0)
    mouse = "mice1"
    train_sess = list(proto["train_sessions"])
    held = proto["heldout_session"]

    cubes: dict[str, np.ndarray] = {}
    for sess in train_sess + [held]:
        key = f"{mouse}/{sess}"
        block = proto["blocks"][key]
        flat = count_matrix(block, bin_ms=5, binary=False, average_trials=True)
        assert flat.shape[1] == N_UNITS * T_BINS
        # Val-S2 held session: block-own RankGauss (same call — own block)
        rg = rank_gauss_block(flat.astype(np.float32))
        cubes[key] = rg.reshape(len(block), N_UNITS, T_BINS).astype(np.float16)

    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    by_g: dict[int, list] = {}
    for it in fit:
        by_g.setdefault(int(it["target"]), []).extend(it["members"])
    assert len(by_g) == 2408
    y_ids = np.array(sorted(by_g.keys()), np.int64)
    X_tr = np.zeros((2408, 9, N_UNITS, T_BINS), np.float16)
    for i, g in enumerate(y_ids):
        mems = by_g[g][:9]
        reps = [cubes[m.block_key][m.sample_index] for m in mems]
        while len(reps) < 9:
            reps.append(reps[len(reps) % max(len(reps), 1)])
        X_tr[i] = np.stack(reps[:9], 0)
    I_tr = (pictures[y_ids] >= 128).astype(np.float32)[:, None]
    X_tr_flat = X_tr.reshape(2408, 9, N_UNITS * T_BINS)

    # Val-S2
    s2 = [it for it in proto["val_s2"] if it["mouse"] == mouse]
    assert len(s2) == 2408, len(s2)
    X_s2 = np.zeros((2408, 4, N_UNITS, T_BINS), np.float16)
    y_s2 = np.zeros(2408, np.int64)
    n_s2 = np.zeros(2408, np.int32)
    for i, it in enumerate(s2):
        y_s2[i] = int(it["target"])
        mems = it["members"][:4]
        n_s2[i] = len(mems)
        for j, m in enumerate(mems):
            X_s2[i, j] = cubes[m.block_key][m.sample_index]

    # Val-S3
    s3 = [it for it in proto["val_s3"] if it["mouse"] == mouse]
    assert len(s3) == 7224, len(s3)
    X_s3 = np.zeros((7224, N_UNITS, T_BINS), np.float16)
    y_s3 = np.zeros(7224, np.int64)
    for i, it in enumerate(s3):
        y_s3[i] = int(it["target"])
        m = it["members"][0]
        X_s3[i] = cubes[m.block_key][m.sample_index]

    return Engine2Data(
        X_tr=X_tr,
        I_tr=I_tr,
        y_ids=y_ids,
        X_s2=X_s2,
        y_s2=y_s2,
        n_s2=n_s2,
        X_s3=X_s3,
        y_s3=y_s3,
        X_tr_flat_reps=X_tr_flat,
    )


def pool_k(x_reps: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    R = x_reps.shape[0]
    pick = rng.choice(R, size=min(k, R), replace=(k > R))
    return x_reps[pick].astype(np.float32).mean(0)
