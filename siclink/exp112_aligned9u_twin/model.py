"""SharedV1Core + FreeNormSpatialMaskReadout with rank=6, T=9 for 9*U targets."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from siclink.exp109_e2e_v1_twin.model import FreeNormSpatialMaskReadout, SharedV1Core


class JointMultiMouseTwin9U(nn.Module):
    def __init__(self, U1: int = 134, U2: int = 78, T: int = 9, R: int = 6):
        super().__init__()
        self.core = SharedV1Core(13)
        C = self.core.out_ch
        self.readout_m1 = FreeNormSpatialMaskReadout(U1, C=C, T=T, R=R)
        self.readout_m2 = FreeNormSpatialMaskReadout(U2, C=C, T=T, R=R)
        self.T, self.R = T, R

    def forward(self, x):
        f = self.core(x)
        return self.readout_m1(f), self.readout_m2(f)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_sta(self, sta1: np.ndarray, sta2: np.ndarray) -> None:
        with torch.no_grad():
            self.readout_m1.M_raw.copy_(torch.from_numpy(sta1))
            self.readout_m2.M_raw.copy_(torch.from_numpy(sta2))
