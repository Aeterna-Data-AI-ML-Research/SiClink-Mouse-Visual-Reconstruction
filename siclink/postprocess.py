"""OCF-oriented post-processors for continuous stroke maps (train-LOO tuned)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import ndimage

PostName = Literal["hard", "soft_ramp", "hard_morph"]


@dataclass
class PostParams:
    name: PostName
    theta: float = 0.5
    lo: float = 0.3
    hi: float = 0.7
    min_px: int = 3


def binarize_glyphs(pictures: np.ndarray, thr: int = 128) -> np.ndarray:
    """Host-compatible glyph bank: {0,255} via threshold 128."""
    pics = np.asarray(pictures)
    return ((pics >= thr) * 255).astype(np.uint8)


ACTIVE_CROP = (11, 54, 15, 53)  # r0,r1,c0,c1 from deep audit


def apply_postprocess(cont: np.ndarray, params: PostParams) -> np.ndarray:
    """cont: (N,64,64) float roughly in [0,1] → uint8."""
    x = np.asarray(cont, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    if params.name == "hard":
        out = (x >= params.theta).astype(np.float32)
    elif params.name == "soft_ramp":
        lo, hi = params.lo, max(params.hi, params.lo + 1e-3)
        out = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    elif params.name == "hard_morph":
        out = (x >= params.theta).astype(np.float32)
        cleaned = []
        for i in range(len(out)):
            cleaned.append(_drop_small_components(out[i], params.min_px))
        out = np.stack(cleaned, axis=0)
    else:
        raise ValueError(params.name)
    return np.clip(out * 255.0, 0, 255).round().astype(np.uint8)


def _drop_small_components(mask01: np.ndarray, min_px: int) -> np.ndarray:
    lab, n = ndimage.label(mask01 > 0.5)
    if n == 0:
        return mask01
    out = np.zeros_like(mask01)
    for i in range(1, n + 1):
        m = lab == i
        if int(m.sum()) >= min_px:
            out[m] = 1.0
    return out


def tune_postprocess_loo(
    cont_train: np.ndarray,
    gt_uint8: np.ndarray,
    *,
    T_tag: int,
    eval_fn,
    max_tune: int = 64,
) -> PostParams:
    """Pick post-processor maximizing OCF on a train subset (inner calibration)."""
    n = len(cont_train)
    idx = np.arange(n)
    if n > max_tune:
        rng = np.random.default_rng(T_tag + 7)
        idx = rng.choice(n, size=max_tune, replace=False)
    ct = cont_train[idx]
    gt = gt_uint8[idx]
    candidates: list[PostParams] = []
    for th in (0.35, 0.45, 0.55, 0.65):
        candidates.append(PostParams("hard", theta=th))
        candidates.append(PostParams("hard_morph", theta=th, min_px=3 if T_tag >= 4 else 2))
    for lo, hi in ((0.25, 0.65), (0.35, 0.75), (0.2, 0.8)):
        candidates.append(PostParams("soft_ramp", lo=lo, hi=hi))
    best, best_sc = candidates[0], -1.0
    for p in candidates:
        u8 = apply_postprocess(ct, p)
        sc = float(np.mean(eval_fn(u8, gt)))
        if sc > best_sc:
            best, best_sc = p, sc
    return best
