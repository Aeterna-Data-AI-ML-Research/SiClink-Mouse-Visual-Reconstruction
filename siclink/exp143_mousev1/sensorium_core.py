"""Minimal pure-PyTorch Sensorium Stacked2dCore (depth-separable) — no neuralpredictors install."""
from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthSeparableConv2d(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super().__init__()
        self.add_module("in_depth_conv", nn.Conv2d(in_channels, out_channels, 1, bias=bias))
        self.add_module(
            "spatial_conv",
            nn.Conv2d(
                out_channels, out_channels, kernel_size,
                stride=stride, padding=padding, bias=bias, groups=out_channels,
            ),
        )
        self.add_module("out_depth_conv", nn.Conv2d(out_channels, out_channels, 1, bias=bias))


class AdaptiveELU(nn.Module):
    def __init__(self, xshift: float = 0.0, yshift: float = 0.0):
        super().__init__()
        self.xshift, self.yshift = float(xshift), float(yshift)

    def forward(self, x):
        return F.elu(x - self.xshift) + self.yshift


class SensoriumStacked2dCore(nn.Module):
    """Sensorium 2022 SOTA core: 4 layers, depth-separable, pad_input=False, 36×64 gray.

    `stack_all=True` concatenates all 4 layers (C=256) as required by EXP143 multi-layer extract.
    (Sensorium training used stack=-1 = last layer only; we extract all layers for F_v1.)
    """

    def __init__(self, stack_all: bool = True):
        super().__init__()
        self.stack_all = stack_all
        self.hidden_channels = 64
        self.num_layers = 4
        # layer0
        self.layer0 = nn.Sequential(
            nn.Conv2d(1, 64, 9, padding=0, bias=False),
            nn.BatchNorm2d(64, momentum=0.1),
            AdaptiveELU(0.0, 0.0),
        )
        self.layers = nn.ModuleList()
        for _ in range(1, 4):
            self.layers.append(
                nn.Sequential(
                    DepthSeparableConv2d(64, 64, 7, padding=3, bias=False),
                    nn.BatchNorm2d(64, momentum=0.1),
                    AdaptiveELU(0.0, 0.0),
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,1,H,W)
        feats = []
        h = self.layer0(x)
        feats.append(h)
        for layer in self.layers:
            h = layer(h)
            feats.append(h)
        if self.stack_all:
            return torch.cat(feats, dim=1)  # (B, 256, H', W')
        return feats[-1]

    def load_sensorium_state_dict(self, sd: dict) -> list[str]:
        """Map `core.features.layer*.{conv|ds_conv|norm|nonlin}` → our modules. Returns missing."""
        mapped = {}
        for k, v in sd.items():
            if not k.startswith("core.features."):
                continue
            # core.features.layer0.conv.weight → layer0.0.weight
            # core.features.layer0.norm.* → layer0.1.*
            # core.features.layer1.ds_conv.* → layers.0.0.*
            # core.features.layer1.norm.* → layers.0.1.*
            rest = k[len("core.features.") :]
            parts = rest.split(".")
            layer_name, sub = parts[0], parts[1]
            li = int(layer_name.replace("layer", ""))
            if li == 0:
                if sub == "conv":
                    mapped[f"layer0.0.{parts[2]}"] = v
                elif sub == "norm":
                    mapped[f"layer0.1.{parts[2]}"] = v
            else:
                idx = li - 1
                if sub == "ds_conv":
                    # ds_conv.in_depth_conv.weight → layers.i.0.in_depth_conv.weight
                    mapped[f"layers.{idx}.0." + ".".join(parts[2:])] = v
                elif sub == "norm":
                    mapped[f"layers.{idx}.1.{parts[2]}"] = v
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        # nonlin has no params; laplace filter unused
        return list(missing)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def load_pretrained_and_random(
    ckpt_path: Path,
    stack_all: bool = True,
    seed: int = 143,
) -> tuple[SensoriumStacked2dCore, SensoriumStacked2dCore, dict]:
    sd = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(sd, dict):
        raise RuntimeError(f"Unexpected checkpoint type {type(sd)}")
    # accept full model or core-only
    if any(k.startswith("core.") for k in sd):
        core_sd = sd
    else:
        core_sd = {f"core.{k}" if not k.startswith("core.") else k: v for k, v in sd.items()}

    pretrained = SensoriumStacked2dCore(stack_all=stack_all)
    missing = pretrained.load_sensorium_state_dict(core_sd)
    pretrained.eval()
    for p in pretrained.parameters():
        p.requires_grad_(False)

    rng = torch.Generator().manual_seed(seed)
    random = SensoriumStacked2dCore(stack_all=stack_all)
    with torch.no_grad():
        for p in random.parameters():
            if p.ndim >= 2:
                nn.init.kaiming_normal_(p, generator=rng)
            elif p.ndim == 1:
                nn.init.zeros_(p)
        # BN running stats random
        for m in random.modules():
            if isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
                m.running_mean.zero_()
                m.running_var.fill_(1)
    random.eval()
    for p in random.parameters():
        p.requires_grad_(False)

    # L2 distance pretrained vs random
    l2 = 0.0
    for (n1, p1), (n2, p2) in zip(pretrained.named_parameters(), random.named_parameters()):
        assert n1 == n2
        l2 += float((p1.detach().float() - p2.detach().float()).pow(2).sum().sqrt())
    meta = dict(missing_keys=missing, l2_pretrained_vs_random=l2, n_core_params=pretrained.n_params())
    return pretrained, random, meta
