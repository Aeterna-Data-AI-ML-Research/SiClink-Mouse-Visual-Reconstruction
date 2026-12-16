"""Danskin envelope of official OCF (EXP230).

Warp (rigid + 60-step smooth field) is discrete: pick the argmax in
``no_grad``, then run exact autograd through contour energy at that warp.
Gaussians are the same SciPy truncated kernels as ``src.ocf.ocf_native``.

Fails loudly. Does not call ``src.ocf.score`` with a non-cpu/cuda device.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from torch.nn import functional as F

from siclink.metrics import _ensure_vendor_on_path
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

_ensure_vendor_on_path()
from src.ocf import ocf_cuda as gpu
from src.ocf.ocf_native import ANGLES, OFFSETS

SCALES = (1, 2, 4)
PARITY_MAX_ABS = 1e-4
PARITY_TARGET = 3e-6


def sanitize(inputs, outputs):
    return tuple(None if v is None else torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0) for v in inputs)


def attach_div_hooks(y: torch.Tensor) -> None:
    nodes = [y.grad_fn]
    seen: set = set()
    while nodes:
        node = nodes.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if node.name().startswith("DivBackward"):
            node.register_hook(sanitize)
        nodes.extend(n[0] for n in node.next_functions)


@lru_cache(maxsize=None)
def _kernel(n: int, sigma: float, order: int, device: str, dtype: torch.dtype) -> torch.Tensor:
    op = gaussian_filter1d(np.eye(n, dtype=np.float64), sigma, axis=0, order=order, mode="constant")
    return torch.as_tensor(op, device=device, dtype=dtype)


def filt(x: torch.Tensor, sigma: float, dy: int = 0, dx: int = 0) -> torch.Tensor:
    n = x.shape[-1]
    left = _kernel(n, sigma, dy, str(x.device), x.dtype)
    right = _kernel(n, sigma, dx, str(x.device), x.dtype)
    flat = x.reshape(-1, n, n)
    return (left @ (flat @ right.T)).view_as(x)


def unit(x: torch.Tensor) -> torch.Tensor:
    mass = filt(x, 2)
    return mass / mass.sum((-2, -1), keepdim=True).clamp_min(1e-12)


def fields(x: torch.Tensor, sigma: float) -> torch.Tensor:
    xx, yy, xy = filt(x, sigma, 0, 2), filt(x, sigma, 2, 0), filt(x, sigma, 1, 1)
    return torch.stack((xx, 0.5 * (xx + yy) + xy, yy, 0.5 * (xx + yy) - xy), dim=1)


def bound(flow: torch.Tensor) -> torch.Tensor:
    flow = flow * (2 / flow.abs().amax((1, 2, 3), keepdim=True).clamp_min(1e-12)).clamp_max(1)
    gy, gx = torch.gradient(flow, dim=(-2, -1))
    sq = (gy.square() + gx.square()).sum(1, keepdim=True).amax((-2, -1), keepdim=True)
    return flow * (0.45 / sq.sqrt().clamp_min(1e-12)).clamp_max(1)


def smooth(fixed: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    grid = gpu.grid(80, target.device)
    flow = torch.zeros((len(target), 2, 80, 80), device=target.device, dtype=target.dtype)
    moving = unit(target)
    dy, dx = torch.gradient(moving, dim=(-2, -1))
    series = torch.stack((moving, dy, dx), dim=1)
    best = (fixed - moving).square().sum((-2, -1))
    keep = flow
    for _ in range(60):
        warp = gpu.bilinear(series, grid + flow)
        grad = warp[:, 1:]
        res = fixed - warp[:, 0]
        step = res[:, None] * grad / (grad.square().sum(1) + res.square() + 1e-12)[:, None]
        flow = bound(filt(flow + 0.8 * filt(step, 4), 1))
        fitted = gpu.bilinear(series[:, :1], grid + flow)[:, 0]
        err = (fixed - fitted).square().sum((-2, -1))
        keep = torch.where((err < best)[:, None, None, None], flow, keep)
        best = torch.minimum(best, err)
    return gpu.nearest(target, grid + keep)


class GlyphBank:
    """Precompute rigid pose templates for a closed binary gallery."""

    @torch.no_grad()
    def __init__(self, targets: torch.Tensor):
        if targets.ndim != 3 or targets.shape[-2:] != (64, 64):
            raise ValueError(f"gallery must be (G,64,64), got {tuple(targets.shape)}")
        self.raw = targets
        self.padded = F.pad(targets, (8,) * 4)
        rotations = []
        mass = []
        for angle in ANGLES:
            ids, valid = gpu.rotation_index(80, angle, targets.device)
            rotated = (self.padded.flatten(1)[:, ids] * valid).reshape_as(self.padded)
            rotations.append(rotated)
            mass.append(F.pad(unit(rotated), (2,) * 4))
        self.rotations = torch.stack(rotations, 1)
        self.mass = torch.stack(mass, 1)

    @torch.no_grad()
    def align(self, query: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        fixed = unit(F.pad(query, (8,) * 4))
        scores = []
        for angle in range(len(ANGLES)):
            moving = self.mass[:, angle][ids]
            for dy, dx in OFFSETS:
                shifted = moving[:, 2 - dy : 82 - dy, 2 - dx : 82 - dx]
                scores.append((fixed - shifted).abs().sum((1, 2)))
        all_err = torch.stack(scores, 1)
        winner = all_err.argmin(1)
        trans = all_err[:, :25].argmin(1)
        offsets = torch.tensor(OFFSETS, device=query.device, dtype=query.dtype)

        def initial(code: torch.Tensor) -> torch.Tensor:
            rotated = self.rotations[ids, code // 25]
            return gpu.nearest(rotated, gpu.grid(80, rotated.device) - offsets[code % 25][:, :, None, None])

        use = (winner != trans).nonzero().flatten()
        candidates = torch.cat([initial(winner), initial(trans)[use]])
        fitted = smooth(torch.cat([fixed, fixed[use]]), candidates)
        result = fitted[: len(query)]
        if len(use):
            alt = fitted[len(query) :]
            err = (fixed[use] - unit(result[use])).square().sum((1, 2))
            improved = (fixed[use] - unit(alt)).square().sum((1, 2)) < err - 1e-12
            result[use] = torch.where(improved[:, None, None], alt, result[use])
        return result


def _shift_windows(padded: torch.Tensor):
    for y, x in product((2, 1, 0), repeat=2):
        yield padded[..., y : y + 128, x : x + 128]


class WinningCross(torch.autograd.Function):
    """Danskin pick of the 3×3 local agreement offset."""

    @staticmethod
    def forward(ctx, pred_fields, ref_fields, ref_energy):
        wide = F.pad(ref_fields, (1,) * 4)
        winning = torch.zeros_like(ref_energy)
        den = torch.ones_like(ref_energy)
        value = torch.zeros_like(ref_energy)
        which = torch.full_like(ref_energy, -1, dtype=torch.int32)
        for i, (shifted, energy) in enumerate(zip(_shift_windows(wide), _shift_windows(F.pad(ref_energy, (1,) * 4)))):
            cross = filt((pred_fields * shifted).sum(1), 2).clamp_min(0)
            ratio = torch.where(energy > 0, cross / energy.clamp_min(1e-35).sqrt(), 0.0)
            improved = ratio > value
            which = torch.where(improved, i, which)
            winning = torch.where(improved, cross, winning)
            den = torch.where(improved, energy, den)
            value = torch.maximum(value, ratio)
        ctx.save_for_backward(which, wide)
        ctx.mark_non_differentiable(den)
        return winning, den

    @staticmethod
    def backward(ctx, grad_cross, _grad_den):
        which, wide = ctx.saved_tensors
        result = 0
        for i, shifted in enumerate(_shift_windows(wide)):
            result = result + filt(grad_cross * (which == i), 2)[:, None] * shifted
        return result, None, None


def overlap(pred_fields: torch.Tensor, ref_fields: torch.Tensor):
    a = filt(pred_fields.square().sum(1), 2).clamp_min(0)
    b = filt(ref_fields.square().sum(1), 2).clamp_min(0)
    cross, den = WinningCross.apply(pred_fields, ref_fields, b)
    safe = a.clamp_min(1e-30).sqrt() * den.clamp_min(1e-30).sqrt()
    agreement = torch.where((a > 0) & (den > 0), (cross / safe).clamp_max(1).square(), 0.0)
    common = torch.minimum(a, b) * agreement
    shared = common.sum(2).cpu().double().sum(1)
    total = (a + b - common).sum(2).cpu().double().sum(1)
    return shared, total


def ocf_diff(query: torch.Tensor, bank: GlyphBank, ids: torch.Tensor) -> torch.Tensor:
    """Differentiable OCF of ``query`` (B,64,64) in [0,1] vs gallery rows ``ids``."""
    if query.ndim != 3 or query.shape[-2:] != (64, 64):
        raise ValueError(f"query must be (B,64,64), got {tuple(query.shape)}")
    with torch.no_grad():
        aligned = bank.align(query.detach(), ids)
        orig = bank.raw[ids]
        same = (query == orig).flatten(1).all(1)
        empty = (query.flatten(1).sum(1) == 0) | (orig.flatten(1).sum(1) == 0)
        target = F.pad(aligned, (24,) * 4)
        ref_fields = {sigma: fields(target, sigma) for sigma in SCALES}
    pred = F.pad(query, (32,) * 4)
    num = den = 0
    for sigma in SCALES:
        shared, total = overlap(fields(pred, sigma), ref_fields[sigma])
        num = num + shared
        den = den + total
    score = 100 * num / den.clamp_min(1e-30)
    if query.requires_grad:
        attach_div_hooks(score)
        return score
    return torch.where(same.cpu(), torch.full_like(score, 100.0), torch.where(empty.cpu(), torch.zeros_like(score), score))


def ste_uint8(x: torch.Tensor) -> torch.Tensor:
    """Straight-through estimator onto the PNG lattice {0,1/255,...,1}."""
    q = torch.round(x.clamp(0, 1) * 255.0) / 255.0
    return x + (q - x).detach()


def expected_ocf(pixels: torch.Tensor, bank: GlyphBank, ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Per-row E_y[OCF] with ``ids``/``weight`` shaped (N, K)."""
    n, k = ids.shape
    if pixels.shape != (n, 64, 64):
        raise ValueError(f"pixels must be ({n},64,64), got {tuple(pixels.shape)}")
    q = ste_uint8(pixels)[:, None].expand(-1, k, -1, -1).reshape(-1, 64, 64)
    score = ocf_diff(q, bank, ids.reshape(-1))
    w = weight.reshape(-1).to(device=score.device, dtype=score.dtype)
    return (score * w).view(n, k).sum(1)


def optimize_expected_ocf(
    start: torch.Tensor,
    bank: GlyphBank,
    ids: torch.Tensor,
    weight: torch.Tensor,
    *,
    steps: int,
    peak: float,
    chunk_pairs: int = 256,
) -> torch.Tensor:
    """Adam on logit pixels. Returns uint8 (N,64,64)."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    n, k = ids.shape
    if chunk_pairs % k != 0:
        raise ValueError(f"chunk_pairs={chunk_pairs} must be a multiple of K={k}")
    z = torch.logit(start.clamp(0.02, 0.98)).detach().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=peak, foreach=False)
    for i in range(steps):
        opt.param_groups[0]["lr"] = peak * (0.05 + 0.475 * (1 + np.cos(np.pi * i / max(steps - 1, 1))))
        opt.zero_grad(set_to_none=True)
        for j in range(0, ids.numel(), chunk_pairs):
            sl = slice(j, j + chunk_pairs)
            pix = z[j // k : (j + chunk_pairs) // k].sigmoid()
            q = ste_uint8(pix[:, None].expand(-1, k, -1, -1).reshape(-1, 64, 64))
            score = ocf_diff(q, bank, ids.reshape(-1)[sl])
            loss = -(score * weight.reshape(-1)[sl].cpu().to(dtype=score.dtype)).sum()
            loss.backward()
        if z.grad is None or not torch.isfinite(z.grad).all():
            raise RuntimeError(f"non-finite gradient at step {i + 1}")
        opt.step()
    return (z.detach().sigmoid() * 255.0).round().clamp(0, 255).to(torch.uint8)
