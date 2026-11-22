"""Engine 2: Shared multi-mouse Forward-V1 digital twin p(spikes|I)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf

from siclink.models.v1_forward import contour_maps_12, crop_glyph_channels, ledoit_wolf_precision, noise_precision_ll
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


class CoordConv(nn.Module):
    def forward(self, x):
        b, _, h, w = x.shape
        yy = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1).expand(b, 1, h, w)
        xx = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w).expand(b, 1, h, w)
        return torch.cat([x, yy, xx], 1)


class ForwardV1Twin(nn.Module):
    """Shared trunk + per-mouse Gaussian readout banks."""

    def __init__(self, n_units_by_mouse: dict[str, int], width: int = 64):
        super().__init__()
        self.coord = CoordConv()
        self.stem = nn.Sequential(
            nn.Conv2d(13 + 2, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            nn.GELU(),
        )
        self.readouts = nn.ModuleDict()
        self.temps = nn.ParameterDict()
        for mouse, u in n_units_by_mouse.items():
            # spatial Gaussian params + temporal kernel
            self.readouts[mouse] = nn.Sequential(
                nn.AdaptiveAvgPool2d((8, 8)),
                nn.Flatten(),
                nn.Linear(width * 2 * 64, 256),
                nn.GELU(),
                nn.Linear(256, u),
            )
            self.temps[mouse] = nn.Parameter(torch.ones(u))
            self.register_buffer(f"sta_xy_{mouse}", torch.zeros(u, 2))

    def forward(self, x13: torch.Tensor, mouse: str) -> torch.Tensor:
        h = self.stem(self.coord(x13))
        return self.readouts[mouse](h) * F.softplus(self.temps[mouse])


def fit_noise_precision(resid: np.ndarray, max_fit: int = 30000) -> np.ndarray:
    return ledoit_wolf_precision(resid[:max_fit] if len(resid) > max_fit else resid)


def score_bank_ll(
    model: ForwardV1Twin,
    mouse: str,
    query_rates: np.ndarray,
    gch: np.ndarray,
    classes: np.ndarray,
    precision: np.ndarray,
    device: torch.device,
    session_gain: float = 1.0,
    session_bias: float = 0.0,
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(gch[classes]).to(device)
        mu = model(x, mouse).cpu().numpy().astype(np.float32)
    mu = mu * session_gain + session_bias
    q = query_rates.astype(np.float32)
    # marginal match
    q = (q - q.mean(0)) / (q.std(0) + 1e-6) * (mu.std(0) + 1e-6) + mu.mean(0)
    return noise_precision_ll(q, mu, precision)


def build_glyph_channels(bin_pics: np.ndarray, device: torch.device) -> np.ndarray:
    energy = contour_maps_12(bin_pics, device)
    return crop_glyph_channels(bin_pics, energy)
