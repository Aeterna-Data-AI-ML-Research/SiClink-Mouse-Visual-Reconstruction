"""Task3 nested-repeat spike tensors: integer counts, log1p+z input, leakage-safe stats."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from scripts.exp62_research import load_paths, make_fold_splits, read_recording


@dataclass
class FoldMouseData:
    mouse: str
    fold: int
    n_units: int
    glyph_ids: np.ndarray  # (2408,) global picture indices
    # counts: (n_sessions=3 train or 4 raw, n_glyphs, n_repeats, n_units, n_bins)
    train_counts: np.ndarray  # (3, 2408, 3, U, 25) — train sessions × glyphs × train repeats
    held_counts: np.ndarray  # (3, 2408, 1, U, 25) — held repeat per train session
    session_idx_train: np.ndarray  # (3,) session ids 0..3 mapped from fold sessions
    z_mean: np.ndarray  # (U,) fit on train only
    z_std: np.ndarray
    outer_held_keys: set[tuple]


def _session_blocks(root: Path, mouse: str):
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    return {
        e["session"]: e
        for e in blocks
        if e["split"] == "train" and e["mouse"] == mouse
    }


def load_fold_mouse(fold: int, mouse: str, root: Path | None = None) -> FoldMouseData:
    root = root or load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    sp = make_fold_splits(img, seed=0)[fold]
    ids = np.asarray(sp.seen_targets, dtype=np.int64)
    assert len(ids) == 2408
    sess_map = _session_blocks(root, mouse)
    train_sessions = list(sp.train_sessions)
    assert len(train_sessions) == 3
    raw_list = []
    n_units = None
    for s in train_sessions:
        e = sess_map[s]
        arr, _meta = read_recording(root, e)
        # arr: (2748, 4, U, 25) typically
        x = arr[ids]
        assert x.ndim == 4 and x.shape[0] == 2408 and x.shape[1] == 4 and x.shape[-1] == 25
        n_units = int(x.shape[2])
        # integer counts — no clipping
        assert np.issubdtype(x.dtype, np.integer) or np.all(x >= 0)
        raw_list.append(x.astype(np.float32))
    raw = np.stack(raw_list, 0)  # (3, 2408, 4, U, 25)
    train_counts = raw[:, :, :3]
    held_counts = raw[:, :, 3:4]
    flat = train_counts.reshape(-1, n_units, 25)
    z_mean = flat.mean(axis=(0, 2))
    z_std = flat.std(axis=(0, 2)) + 1e-6
    # outer held keys: (session_pos, glyph, repeat=3)
    outer = {(int(si), int(g), 3) for si in range(3) for g in range(2408)}
    return FoldMouseData(
        mouse=mouse,
        fold=fold,
        n_units=n_units,
        glyph_ids=ids,
        train_counts=train_counts,
        held_counts=held_counts,
        session_idx_train=np.arange(3, dtype=np.int64),
        z_mean=z_mean.astype(np.float32),
        z_std=z_std.astype(np.float32),
        outer_held_keys=outer,
    )


def to_model_input(counts: np.ndarray, z_mean: np.ndarray, z_std: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """counts (..., U, T) → log1p(gain*counts) then per-unit z using train stats."""
    x = np.log1p(np.clip(gain, 0.8, 1.25) * np.maximum(counts, 0.0))
    # z over units using train mean/std of log1p counts (approx via raw-count stats on log1p space)
    # Recompute: apply z on log1p using provided mean/std of RAW summed? Protocol: per-session z on log1p.
    # Here z_mean/std are over raw counts; convert consistently by z on log1p using batch-free train stats:
    return ((x - np.log1p(np.maximum(z_mean, 0))[:, None]) / (np.log1p(z_std)[:, None] + 1e-6)).astype(np.float32)


def fit_log1p_z(train_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-unit mean/std of log1p(counts) on train only. train_counts (..., U, T)."""
    x = np.log1p(np.maximum(train_counts, 0.0))
    # collapse all axes except units → (U,)
    axes = tuple(i for i in range(x.ndim) if i != x.ndim - 2)
    mu = x.mean(axis=axes)
    sd = x.std(axis=axes) + 1e-6
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_log1p_z(counts: np.ndarray, mu: np.ndarray, sd: np.ndarray, gain: float = 1.0) -> np.ndarray:
    x = np.log1p(np.clip(gain, 0.8, 1.25) * np.maximum(counts, 0.0))
    # mu/sd are (U,); broadcast over leading dims and time
    return ((x - mu[..., None]) / sd[..., None]).astype(np.float32)


def mine_hard_negatives_train_only(
    train_counts: np.ndarray,
    K: int = 64,
    seed: int = 81,
) -> np.ndarray:
    """Per-glyph top-K confused glyphs from train-repeat neural templates.

    Uses mean firing over train repeats; similarity among glyphs.
    Returns (2408, K) indices into glyph axis. Never uses held repeat.
    """
    rng = np.random.default_rng(seed)
    # (S, G, R, U, T) → (G, U) mean template
    tmpl = train_counts.mean(axis=(0, 2)).sum(-1)  # (G, U)
    tmpl = tmpl / (np.linalg.norm(tmpl, axis=1, keepdims=True) + 1e-8)
    sim = tmpl @ tmpl.T
    np.fill_diagonal(sim, -np.inf)
    # top-K hard (most similar ≠ self)
    hard = np.argpartition(sim, -K, axis=1)[:, -K:]
    # shuffle columns for stochasticity
    for i in range(len(hard)):
        rng.shuffle(hard[i])
    return hard.astype(np.int64)
