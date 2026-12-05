"""128×128 ImageNet-normalized crisp binary glyph tensors for ConvNeXt."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def build_X_imagenet128(crisp64: np.ndarray) -> np.ndarray:
    """crisp (G,64,64) float {0,1} → (G,3,128,128) ImageNet-normalized."""
    assert crisp64.ndim == 3 and crisp64.shape[1:] == (64, 64)
    t = torch.from_numpy(crisp64[:, None].astype(np.float32))  # G,1,64,64
    t = F.interpolate(t, size=(128, 128), mode="bilinear", align_corners=False)
    t = t.repeat(1, 3, 1, 1).numpy()
    return ((t - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
