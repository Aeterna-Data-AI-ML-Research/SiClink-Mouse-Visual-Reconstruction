"""Pretrained ConvNeXt-Tiny (Stage1–3) + 16×16 FPN + Sensorium factorized readout."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

PRETRAINED_STEM_STD = 0.04675856977701187  # IMAGENET1K_V1 features[0][0].weight.std()


class ChannelLN(nn.Module):
    """Channel-wise LayerNorm for NCHW (no BatchNorm)."""

    def __init__(self, c: int):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class FPNTap(nn.Module):
    def __init__(self, drop: float = 0.20):
        super().__init__()
        self.p1 = nn.Sequential(ChannelLN(96), nn.Conv2d(96, 96, 1), nn.GELU())
        self.p2 = nn.Sequential(ChannelLN(192), nn.Conv2d(192, 96, 1), nn.GELU())
        self.p3 = nn.Sequential(ChannelLN(384), nn.Conv2d(384, 64, 1), nn.GELU())
        self.drop = nn.Dropout2d(drop)
        self.out_ch = 256

    def forward(self, f1: torch.Tensor, f2: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        # f1: 32×32×96 → pool 16×16; f2: 16×16×192; f3: 8×8×384 → up 16×16
        a = self.p1(F.avg_pool2d(f1, 2))
        b = self.p2(f2)
        c = self.p3(F.interpolate(f3, size=(16, 16), mode="bilinear", align_corners=False))
        return self.drop(torch.cat([a, b, c], 1))


class FactorizedSpatialReadout(nn.Module):
    """Softplus-normalized 16×16 RF mask + linear 256→T projection per neuron."""

    def __init__(self, U: int, C: int = 256, T: int = 9):
        super().__init__()
        self.U, self.C, self.T = U, C, T
        self.spatial_logits = nn.Parameter(torch.randn(U, 16, 16) * 0.02)
        self.W = nn.Parameter(torch.randn(U, C, T) * 0.02)
        self.b = nn.Parameter(torch.zeros(U, T))

    def masks(self) -> torch.Tensor:
        m = F.softplus(self.spatial_logits)
        return m / (m.sum(dim=(1, 2), keepdim=True) + 1e-6)

    def forward(self, F_fpn: torch.Tensor) -> torch.Tensor:
        M = self.masks()
        h = torch.einsum("bchw,uhw->buc", F_fpn, M)  # B,U,C
        return torch.einsum("buc,uct->but", h, self.W) + self.b

    def reg_M(self) -> torch.Tensor:
        M = self.masks()
        l1 = M.abs().mean()
        tv = (M[:, :, 1:] - M[:, :, :-1]).abs().mean() + (M[:, 1:, :] - M[:, :-1, :]).abs().mean()
        return 1e-3 * l1 + 5e-3 * tv

    def median_rf_l1_ratio(self) -> float:
        with torch.no_grad():
            M = self.masks().detach().cpu().numpy()
            l1 = np.abs(M).reshape(self.U, -1).sum(1)
            return float(np.median(l1 / (256**0.5)))


class PretrainedConvNeXtV1Twin(nn.Module):
    """
    ConvNeXt-Tiny features[0..5] (Stage1+2+3), drop Stage4; FPN→16×16×256;
    per-mouse factorized readouts → (B,U,T).
    """

    def __init__(self, U1: int = 134, U2: int = 78, T: int = 9, freeze_backbone: bool = False):
        super().__init__()
        try:
            weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
            backbone = convnext_tiny(weights=weights)
        except Exception as e:  # NEVER silently fall back to random init
            raise RuntimeError(f"FAILED to load pretrained ConvNeXt-Tiny IMAGENET1K_V1: {e}") from e
        self.features = backbone.features  # keep full Sequential; only call [0..5]
        # Drop Stage4 from trainable set by freezing features[6..] always
        for i, block in enumerate(self.features):
            if i >= 6:
                for p in block.parameters():
                    p.requires_grad = False
        if freeze_backbone:
            for i in range(6):
                for p in self.features[i].parameters():
                    p.requires_grad = False
        self.fpn = FPNTap(0.20)
        self.readout_m1 = FactorizedSpatialReadout(U1, C=256, T=T)
        self.readout_m2 = FactorizedSpatialReadout(U2, C=256, T=T)
        self.freeze_backbone = freeze_backbone
        self._stem_std = float(self.features[0][0].weight.detach().std().cpu())

    def forward_features(self, x: torch.Tensor):
        x0 = self.features[0](x)
        f1 = self.features[1](x0)  # 32×32×96
        f2 = self.features[3](self.features[2](f1))  # 16×16×192
        f3 = self.features[5](self.features[4](f2))  # 8×8×384
        return self.fpn(f1, f2, f3)

    def forward(self, x: torch.Tensor):
        f = self.forward_features(x)
        return self.readout_m1(f), self.readout_m2(f)

    def n_params_backbone(self) -> int:
        return sum(p.numel() for i in range(6) for p in self.features[i].parameters())

    def n_params_head(self) -> int:
        return sum(p.numel() for p in list(self.fpn.parameters()) + list(self.readout_m1.parameters()) + list(self.readout_m2.parameters()))

    def param_groups(self, lr_bb: float = 1.5e-4, lr_head: float = 3e-3, wd: float = 0.05):
        bb, head = [], []
        for i in range(6):
            for p in self.features[i].parameters():
                if p.requires_grad:
                    bb.append(p)
        for mod in (self.fpn, self.readout_m1, self.readout_m2):
            head.extend(p for p in mod.parameters() if p.requires_grad)
        groups = []
        if bb:
            groups.append({"params": bb, "lr": lr_bb, "weight_decay": wd})
        groups.append({"params": head, "lr": lr_head, "weight_decay": wd})
        return groups

    def assert_pretrained(self) -> None:
        std = float(self.features[0][0].weight.detach().std().cpu())
        # pretrained ~0.047; kaiming ~0.020 — require near pretrained
        assert abs(std - PRETRAINED_STEM_STD) < 0.01, (std, PRETRAINED_STEM_STD)
        assert not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in self.modules())
