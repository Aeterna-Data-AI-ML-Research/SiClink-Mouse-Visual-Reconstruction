"""5 ms Anscombe trial cubes with session-invariant block marginal norm."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .features import BlockData, apply_vst, count_matrix
from .paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

N_BINS_5MS = 50  # 0–250 ms


def soft_clip_np(z: np.ndarray, c: float = 5.0) -> np.ndarray:
    return (c * np.tanh(z / c)).astype(np.float32)


def block_trial_cubes_5ms(block: BlockData) -> np.ndarray:
    """Return (n_samples, n_units, 50) Anscombe 5 ms counts.

    Train NPZs store each repeat as its own sample (typically 1 trial). Using
    ``count_matrix(..., average_trials=True)`` matches per-sample trial means
    and is vectorized.
    """
    flat = count_matrix(block, bin_ms=5, binary=False, average_trials=True)
    n_bins = flat.shape[1] // block.n_units
    assert n_bins == N_BINS_5MS, f"expected {N_BINS_5MS} bins, got {n_bins}"
    cube = flat.reshape(len(block), block.n_units, n_bins)
    return apply_vst(cube, "anscombe")


def block_marginal_normalize(cube: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-unit mean/std over (samples, time); soft-clip. Returns z, mu, sd."""
    # cube: (S, N, T)
    mu = cube.mean(axis=(0, 2), keepdims=True)
    sd = cube.std(axis=(0, 2), keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    z = (cube - mu) / sd
    return soft_clip_np(z), mu.astype(np.float32), sd.astype(np.float32)


def build_session_cube_cache(blocks: dict[str, BlockData]) -> dict[str, dict]:
    """Per block_key: {cube (S,N,50), mu, sd}."""
    cache = {}
    for key, block in blocks.items():
        raw = block_trial_cubes_5ms(block)
        z, mu, sd = block_marginal_normalize(raw)
        cache[key] = {
            "cube": z,
            "mu": mu,
            "sd": sd,
            "n_units": int(block.n_units),
            "mouse": block.mouse,
            "session": block.session,
        }
        print(f"  st-cache {key} {z.shape}", flush=True)
    return cache


def save_cube_cache(cache: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for k, v in cache.items():
        safe = k.replace("/", "__")
        payload[f"{safe}__cube"] = v["cube"]
        payload[f"{safe}__mu"] = v["mu"]
        payload[f"{safe}__sd"] = v["sd"]
        payload[f"{safe}__n_units"] = np.array([v["n_units"]], dtype=np.int32)
    np.savez_compressed(path, **payload)


def load_cube_cache(path: Path) -> dict[str, dict]:
    out = {}
    with np.load(path, allow_pickle=False) as z:
        keys = {k.split("__cube")[0] for k in z.files if k.endswith("__cube")}
        for safe in keys:
            key = safe.replace("__", "/", 1)
            out[key] = {
                "cube": z[f"{safe}__cube"],
                "mu": z[f"{safe}__mu"],
                "sd": z[f"{safe}__sd"],
                "n_units": int(z[f"{safe}__n_units"][0]),
            }
    return out


def gather_group_trials(
    cache: dict,
    members: list,
    *,
    k: int,
    rng: np.random.Generator,
    bootstrap: bool = False,
) -> np.ndarray:
    """Return (k, N, 50) from same-session members."""
    idxs = [int(m.sample_index) for m in members]
    key = members[0].block_key
    cube = cache[key]["cube"]
    if bootstrap or k > len(idxs):
        pick = rng.choice(idxs, size=k, replace=True)
    else:
        pick = rng.choice(idxs, size=min(k, len(idxs)), replace=False)
        if len(pick) < k:
            extra = rng.choice(idxs, size=k - len(pick), replace=True)
            pick = np.concatenate([pick, extra])
    return cube[np.asarray(pick, dtype=np.int64)].astype(np.float32)


def crop_glyphs01(bin_pics: np.ndarray) -> np.ndarray:
    from .postprocess import ACTIVE_CROP

    r0, r1, c0, c1 = ACTIVE_CROP
    g = (bin_pics[:, r0:r1, c0:c1].astype(np.float32) / 255.0)
    return g[:, None, :, :]  # (G,1,H,W)
