#!/usr/bin/env python3
"""D8 smoke: residual temporal CNN vs pooled-input control (Codex review_06).

Feasibility only — not a score claim. Asserts:
  - ≥300k trainable params, equal counts temporal vs pooled
  - input shape (B, U, 25); pooled recovers N by sum
  - synthetic equal-total / different-timing → identical pooled, distinct temporal inputs
  - MPS (or CPU fallback) forward + one Adam step with finite grads / falling loss
  - demo_dataset path when present

ALLOW_KAGGLE_SUBMIT=False. No cloud.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "d8_temporal_rcnn_smoke"
N_BINS = 25
PROJ = 192
N_CLASSES_SMOKE = 64


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.n1 = nn.GroupNorm(8, ch)
        self.n2 = nn.GroupNorm(8, ch)

    def forward(self, x):
        y = self.conv(F.gelu(self.n1(x)))
        return F.gelu(self.n2(x + y))


class TemporalRCNN(nn.Module):
    """Per Codex: project U→192, 4 residual dilated convs, 5-segment pool, class head."""

    def __init__(self, n_units: int, n_classes: int):
        super().__init__()
        self.proj = nn.Conv1d(n_units, PROJ, kernel_size=1)
        self.blocks = nn.ModuleList([ResBlock(PROJ, d) for d in (1, 2, 4, 8)])
        self.head = nn.Linear(PROJ * 5, n_classes)

    def forward(self, x):
        # x: (B, U, T)
        h = self.proj(x)
        for b in self.blocks:
            h = b(h)
        # 5 ordered segments
        segs = []
        T = h.shape[-1]
        edges = np.linspace(0, T, 6, dtype=int)
        for i in range(5):
            segs.append(h[:, :, edges[i] : edges[i + 1]].mean(-1))
        z = torch.cat(segs, dim=1)
        return self.head(z)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def make_pooled(x: torch.Tensor) -> torch.Tensor:
    """Broadcast N/T to every bin — capacity-matched control input."""
    n = x.sum(dim=-1, keepdim=True)  # (B,U,1)
    return (n / x.shape[-1]).expand_as(x)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    report = {"device": str(device), "allow_kaggle_submit": False}

    # mice1-like width
    U = 134
    model_t = TemporalRCNN(U, N_CLASSES_SMOKE).to(device)
    model_p = TemporalRCNN(U, N_CLASSES_SMOKE).to(device)
    # identical init
    model_p.load_state_dict(model_t.state_dict())
    pt, pp = count_params(model_t), count_params(model_p)
    report["params_temporal"] = pt
    report["params_pooled"] = pp
    report["params_ge_300k"] = pt >= 300_000
    report["params_equal"] = pt == pp
    assert pt == pp and pt >= 300_000, (pt, pp)

    # synthetic equal-total different timing
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, size=(8, U, N_BINS)).astype(np.float32)
    b = a.copy()
    # move mass within bins while preserving totals
    for i in range(8):
        for u in range(U):
            tot = a[i, u].sum()
            b[i, u] = 0
            b[i, u, :5] = tot / 5  # early peak
    xa = torch.from_numpy(a).to(device)
    xb = torch.from_numpy(b).to(device)
    pa, pb = make_pooled(xa), make_pooled(xb)
    report["pooled_identical_on_equal_total"] = bool(torch.allclose(pa, pb, atol=1e-5))
    report["temporal_inputs_differ"] = bool((xa - xb).abs().sum() > 1)
    report["pooled_recovers_N"] = bool(torch.allclose(pa.sum(-1), xa.sum(-1), atol=1e-4))
    assert report["pooled_identical_on_equal_total"] and report["temporal_inputs_differ"]

    # throughput / memory benchmark
    B = 32
    x = torch.randn(B, U, N_BINS, device=device)
    # warmup
    for _ in range(3):
        model_t(x).sum().backward()
        model_t.zero_grad(set_to_none=True)
    if device.type == "mps":
        torch.mps.synchronize()
    t1 = time.perf_counter()
    n_iters = 20
    for _ in range(n_iters):
        logits = model_t(x)
        loss = F.cross_entropy(logits, torch.randint(0, N_CLASSES_SMOKE, (B,), device=device))
        loss.backward()
        model_t.zero_grad(set_to_none=True)
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - t1
    report["batch"] = B
    report["forward_backward_ms_per_iter"] = 1000 * elapsed / n_iters
    report["samples_per_s"] = B * n_iters / elapsed

    # training behavior: falling loss
    opt = torch.optim.Adam(model_t.parameters(), lr=1e-3)
    y = torch.randint(0, N_CLASSES_SMOKE, (B,), device=device)
    losses = []
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model_t(x), y)
        assert torch.isfinite(loss)
        loss.backward()
        for p in model_t.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all()
        opt.step()
        losses.append(float(loss.detach().cpu()))
    report["loss_start"] = losses[0]
    report["loss_end"] = losses[-1]
    report["loss_decreased"] = losses[-1] < losses[0]

    # demo path presence (optional load)
    demo = ROOT / "data" / "demo_dataset"
    report["demo_dataset_present"] = demo.exists()
    report["smoke_pass"] = all(
        [
            report["params_ge_300k"],
            report["params_equal"],
            report["pooled_identical_on_equal_total"],
            report["pooled_recovers_N"],
            report["loss_decreased"],
        ]
    )
    report["elapsed_s"] = time.perf_counter() - t0
    report["gpu_proposal"] = None  # Codex: no GPU until MPS fold-0 ≥+0.5 OCF gate
    report["next_if_smoke_pass"] = "local MPS mice1 Fold-0 full Val-S2/S3 vs RC5∘SK + pooled control; $0 cloud"
    (OUT / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print("SMOKE", "PASS" if report["smoke_pass"] else "FAIL")
    return 0 if report["smoke_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
