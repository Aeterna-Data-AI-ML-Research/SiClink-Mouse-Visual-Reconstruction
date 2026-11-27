"""Lightweight frozen alexnet_bn_ir features.7 extractor (no mouse_vision install).

Checkpoint: third_party/mouse-vision/model_ckpts/alexnet_bn_ir.pt
Source commit pin: see runs/exp24_mouse_vision_t2/AUDIT.md
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
LAYER_NAME = "features.7"
LAYER_INDEX = 7  # MaxPool after second conv block in AlexNetBN


class AlexNetBN(nn.Module):
    """Match mouse_vision.models.imagenet_models.alexnet.AlexNetBN (IR 64×64)."""

    def __init__(self, num_classes: int = 1000, pool_size: int = 6, drop_final_fc: bool = True):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((pool_size, pool_size))
        if drop_final_fc:
            self.classifier = nn.Sequential(
                nn.Dropout(),
                nn.Linear(256 * pool_size * pool_size, 4096),
                nn.BatchNorm1d(4096),
                nn.ReLU(inplace=True),
                nn.Dropout(),
                nn.Linear(4096, 4096),
                nn.BatchNorm1d(4096),
                nn.ReLU(inplace=True),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Dropout(),
                nn.Linear(256 * pool_size * pool_size, 4096),
                nn.BatchNorm1d(4096),
                nn.ReLU(inplace=True),
                nn.Dropout(),
                nn.Linear(4096, 4096),
                nn.BatchNorm1d(4096),
                nn.ReLU(inplace=True),
                nn.Linear(4096, num_classes),
            )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_alexnet_bn_ir(ckpt_path: Path, device: Optional[torch.device] = None) -> AlexNetBN:
    device = device or torch.device("cpu")
    model = AlexNetBN(pool_size=6, drop_final_fc=True)
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = obj["model_state_dict"]
    new_sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch missing={missing} unexpected={unexpected}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model.to(device)


def glyphs_to_imagenet_tensor(
    pics_u8: np.ndarray,
    *,
    polarity: str = "white_on_black",
) -> torch.Tensor:
    """[N,64,64] uint8 → [N,3,64,64] float ImageNet-normalized. No resize/crop."""
    assert pics_u8.ndim == 3 and pics_u8.shape[1:] == (64, 64), pics_u8.shape
    x = pics_u8.astype(np.float32) / 255.0
    if polarity == "black_on_white":
        x = 1.0 - x
    elif polarity != "white_on_black":
        raise ValueError(polarity)
    # replicate grayscale → RGB; keep full 64×64 canvas (native IR input size)
    t = torch.from_numpy(x)[:, None, :, :].repeat(1, 3, 1, 1)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32)[None, :, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32)[None, :, None, None]
    return (t - mean) / std


@torch.no_grad()
def extract_features7(
    model: AlexNetBN,
    pics_u8: np.ndarray,
    *,
    device: Optional[torch.device] = None,
    batch_size: int = 256,
    polarity: str = "white_on_black",
) -> np.ndarray:
    """Return flattened features.7 activations [N, D] float32."""
    device = device or next(model.parameters()).device
    model.eval()
    acts: dict = {}

    def _hook(_m, _i, o):
        acts["f7"] = o.detach()

    handle = model.features[LAYER_INDEX].register_forward_hook(_hook)
    outs = []
    try:
        for i in range(0, len(pics_u8), batch_size):
            xb = glyphs_to_imagenet_tensor(pics_u8[i : i + batch_size], polarity=polarity).to(device)
            _ = model(xb)
            f = acts["f7"].reshape(acts["f7"].shape[0], -1).float().cpu().numpy()
            outs.append(f.astype(np.float32))
    finally:
        handle.remove()
    feat = np.concatenate(outs, 0)
    if not np.isfinite(feat).all():
        raise RuntimeError("Non-finite features.7 activations")
    return feat


def cache_key(ckpt_sha: str, polarity: str, pics_sha: str) -> str:
    raw = f"alexnet_bn_ir|{ckpt_sha}|{LAYER_NAME}|{polarity}|64x64_native|{pics_sha}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def pictures_content_sha(pics_u8: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(pics_u8).tobytes())
    h.update(np.array(pics_u8.shape, np.int64).tobytes())
    return h.hexdigest()
