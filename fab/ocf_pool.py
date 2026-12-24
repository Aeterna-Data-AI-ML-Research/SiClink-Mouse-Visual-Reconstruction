"""Exact PNG-parity OCF for (pred glyph, truth glyph) pairs, with a directed memo.

Kept import-light on purpose: spawn workers re-import the caller's main module,
so nothing here may pull in torch. Only the official metric fills new cells.
"""
from __future__ import annotations

import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from siclink.metrics import eval_ocf_uint8
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
assert os.environ.get("NO_SUBMIT") == "True" and os.environ.get("ALLOW_KAGGLE_SUBMIT") == "False"

N_BANK = 2748
# Directed (pred, truth) memos already verified against the official scorer by their owners.
SEEDS = (
    Path(".cache_tmp/exp216_220/memo_0.npz"),
    Path("runs/exp228_whitened_v1_cnn/strict/exact_extra.npz"),
    Path("runs/exp228b_calib_repair/extra.npz"),
)


def _chunk(pair):
    return eval_ocf_uint8(pair[0], pair[1], device="cpu", batch_size=4)


class ExactTable:
    """table[pred, truth] = official OCF of binarized glyph `pred` scored against glyph `truth`."""

    def __init__(self, pix: np.ndarray, cache: Path, workers: int = 6):
        assert pix.shape == (N_BANK, 64, 64) and pix.dtype == np.uint8
        assert set(np.unique(pix)) <= {0, 255}
        self.pix, self.cache, self.workers = pix, Path(cache), workers
        self.table = np.full((N_BANK, N_BANK), np.nan, dtype=np.float32)
        self.extra = np.full_like(self.table, np.nan)
        for path in SEEDS:
            if path.exists():
                with np.load(path) as z:
                    self.table[z["i"], z["j"]] = z["v"]
        if self.cache.exists():
            with np.load(self.cache) as z:
                self.table[z["i"], z["j"]] = self.extra[z["i"], z["j"]] = z["v"]
        self.fresh = 0

    def _compute(self, pairs: np.ndarray, pool) -> np.ndarray:
        parts = np.array_split(pairs, (len(pairs) + 15) // 16)
        jobs = [(self.pix[b[:, 0]], self.pix[b[:, 1]]) for b in parts]
        return np.concatenate(pool.map(_chunk, jobs, chunksize=1))

    def _save(self):
        i, j = np.where(np.isfinite(self.extra))
        tmp = self.cache.with_suffix(".partial.npz")
        np.savez(tmp, i=i, j=j, v=self.extra[i, j])
        tmp.replace(self.cache)

    def verify(self, n: int = 96, seed: int = 228) -> float:
        """Recompute a random sample of memo cells with the official scorer."""
        known = np.argwhere(np.isfinite(self.table))
        rows = known[np.random.default_rng(seed).choice(len(known), n, replace=False)]
        with get_context("spawn").Pool(self.workers) as pool:
            err = float(np.abs(self._compute(rows, pool) - self.table[tuple(rows.T)]).max())
        assert err < 1e-4, f"memo disagrees with official OCF: {err}"
        return err

    def score(self, pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
        pred, truth = np.asarray(pred, np.int64).ravel(), np.asarray(truth, np.int64).ravel()
        assert pred.shape == truth.shape
        pairs = np.unique(np.stack([pred, truth], 1), axis=0)
        missing = pairs[np.isnan(self.table[tuple(pairs.T)])]
        if len(missing):
            with get_context("spawn").Pool(self.workers) as pool:
                for start in range(0, len(missing), 960):
                    rows = missing[start:start + 960]
                    vals = self._compute(rows, pool)
                    assert np.isfinite(vals).all()
                    self.table[tuple(rows.T)] = self.extra[tuple(rows.T)] = vals
                    self._save()
            self.fresh += len(missing)
        out = self.table[pred, truth].astype(np.float64)
        assert np.isfinite(out).all() and out.min() >= 0 and out.max() <= 100.0001
        return out
