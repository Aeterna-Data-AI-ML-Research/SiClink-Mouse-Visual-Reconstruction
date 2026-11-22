"""Spawn-safe closed-bank exact OCF memoizer + calibrated hybrid Soft-IoU matrix.

Never run live ``src.ocf.score`` inside N×M candidate loops — look up here.
All SVD / calibration math stays on CPU float32/float64.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from .metrics import eval_ocf_uint8
from .paths import ALLOW_KAGGLE_SUBMIT, find_repo_root

assert ALLOW_KAGGLE_SUBMIT is False

MEMO_PATH = find_repo_root() / ".cache_tmp" / "exact_pair_ocf_memo.npz"
HYBRID_PATH = find_repo_root() / ".cache_tmp" / "S_hybrid_ocf.npz"


def _pair_key(i: int, j: int) -> tuple[int, int]:
    return (int(i), int(j))


class ExactPairOCFMemo:
    """Persistent asymmetric ``src.ocf.score(pred=I_i, gt=I_j)`` memo for crisp glyphs."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else MEMO_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._dict: dict[tuple[int, int], float] = {}
        self._dirty = False
        if self.path.exists():
            self.load()

    def load(self) -> None:
        z = np.load(self.path, allow_pickle=False)
        i = np.asarray(z["i"], dtype=np.int64)
        j = np.asarray(z["j"], dtype=np.int64)
        v = np.asarray(z["v"], dtype=np.float32)
        self._dict = {(_pair_key(a, b)): float(c) for a, b, c in zip(i, j, v)}

    def save(self) -> None:
        if not self._dirty and self.path.exists():
            return
        keys = list(self._dict.keys())
        if not keys:
            np.savez_compressed(
                self.path,
                i=np.zeros(0, np.int64),
                j=np.zeros(0, np.int64),
                v=np.zeros(0, np.float32),
            )
            self._dirty = False
            return
        i = np.array([k[0] for k in keys], dtype=np.int64)
        j = np.array([k[1] for k in keys], dtype=np.int64)
        v = np.array([self._dict[k] for k in keys], dtype=np.float32)
        np.savez_compressed(self.path, i=i, j=j, v=v)
        self._dirty = False

    def __len__(self) -> int:
        return len(self._dict)

    def get(self, i: int, j: int) -> float | None:
        return self._dict.get(_pair_key(i, j))

    def set(self, i: int, j: int, val: float) -> None:
        self._dict[_pair_key(i, j)] = float(val)
        self._dirty = True

    def seed_from_neighbors(self, neighbors_npz: Path, *, n_glyphs: int) -> int:
        """Seed from ``exact_ocf_neighbors.npz`` (i,j,v). Also force diagonal = 100."""
        n_before = len(self._dict)
        for d in range(n_glyphs):
            self.set(d, d, 100.0)
        if neighbors_npz.exists():
            z = np.load(neighbors_npz)
            for a, b, c in zip(z["i"], z["j"], z["v"]):
                a, b = int(a), int(b)
                # stored pairs may be ordered; keep asymmetric slots filled both ways if only one known
                self.set(a, b, float(c))
                # if undirected cache, mirror (host OCF is asymmetric; leave unset for reverse)
        return len(self._dict) - n_before

    def seed_from_cuda_bank(self, bank_npz: Path) -> int:
        if not bank_npz.exists():
            return 0
        z = np.load(bank_npz, allow_pickle=True)
        keys = list(z.keys())
        n0 = len(self._dict)
        if "S" in keys:
            S = np.asarray(z["S"])
            G = S.shape[0]
            ii, jj = np.nonzero(np.isfinite(S))
            for a, b in zip(ii.tolist(), jj.tolist()):
                self.set(a, b, float(S[a, b]))
            for d in range(G):
                self.set(d, d, 100.0)
        elif {"i", "j", "v"}.issubset(keys):
            for a, b, c in zip(z["i"], z["j"], z["v"]):
                self.set(int(a), int(b), float(c))
        return len(self._dict) - n0


def _score_pair_worker(args):
    """Top-level for spawn: (pred_u8, gt_u8, i, j) → (i, j, score)."""
    pred, gt, i, j = args
    sc = float(eval_ocf_uint8(pred[None], gt[None], device="cpu", batch_size=1)[0])
    return int(i), int(j), sc


def eval_ocf_closed_bank(
    pred_ids: np.ndarray,
    gt_ids: np.ndarray,
    bin_pics: np.ndarray,
    memo: ExactPairOCFMemo,
    *,
    n_workers: int = 4,
    save_every: int = 64,
) -> np.ndarray:
    """O(1) memo lookup; spawn-compute only missing ``(pred, gt)`` pairs."""
    pred_ids = np.asarray(pred_ids, dtype=np.int64).ravel()
    gt_ids = np.asarray(gt_ids, dtype=np.int64).ravel()
    assert pred_ids.shape == gt_ids.shape
    out = np.full(len(pred_ids), np.nan, dtype=np.float32)
    missing_keys: dict[tuple[int, int], list[int]] = {}
    for k, (p, g) in enumerate(zip(pred_ids.tolist(), gt_ids.tolist())):
        if p == g:
            out[k] = 100.0
            memo.set(p, g, 100.0)
            continue
        hit = memo.get(p, g)
        if hit is not None:
            out[k] = hit
        else:
            missing_keys.setdefault(_pair_key(p, g), []).append(k)
    if missing_keys:
        jobs = [(bin_pics[i], bin_pics[j], i, j) for (i, j) in missing_keys.keys()]
        ctx = mp.get_context("spawn")
        if n_workers <= 1 or len(jobs) < 4:
            results = [_score_pair_worker(j) for j in jobs]
        else:
            with ctx.Pool(processes=min(n_workers, len(jobs))) as pool:
                results = pool.map(_score_pair_worker, jobs, chunksize=1)
        for i, j, sc in results:
            memo.set(i, j, sc)
            for k in missing_keys[_pair_key(i, j)]:
                out[k] = sc
        memo.save()
    if np.isnan(out).any():
        raise RuntimeError(f"eval_ocf_closed_bank left {int(np.isnan(out).sum())} NaNs")
    return out


def verify_memo_vs_direct(
    memo: ExactPairOCFMemo,
    bin_pics: np.ndarray,
    *,
    n: int = 200,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    G = len(bin_pics)
    # ensure some known pairs exist
    keys = [k for k in memo._dict if k[0] != k[1]]
    if len(keys) < n:
        # sample diagonals + random
        pairs = [(int(a), int(a)) for a in rng.choice(G, size=min(n // 4, G), replace=False)]
        while len(pairs) < n:
            a, b = int(rng.integers(0, G)), int(rng.integers(0, G))
            pairs.append((a, b))
    else:
        sel = rng.choice(len(keys), size=min(n, len(keys)), replace=False)
        pairs = [keys[i] for i in sel]
    pred = np.array([p[0] for p in pairs], np.int64)
    gt = np.array([p[1] for p in pairs], np.int64)
    # force recompute path for pairs not in memo by temporarily clearing? No — compare memo vs direct
    bank = eval_ocf_closed_bank(pred, gt, bin_pics, memo, n_workers=2)
    direct = []
    for p, g in zip(pred.tolist(), gt.tolist()):
        direct.append(float(eval_ocf_uint8(bin_pics[p][None], bin_pics[g][None], device="cpu")[0]))
    direct = np.asarray(direct, np.float32)
    return float(np.max(np.abs(bank - direct)))


def calibrate_hybrid_ocf(
    S_shift: np.ndarray,
    memo: ExactPairOCFMemo,
    *,
    min_pairs: int = 200,
) -> tuple[np.ndarray, dict]:
    """Fit monotonic 2nd-order ridge ``f(S_shift) → exact_ocf`` on known pairs; overwrite exacts."""
    S = np.asarray(S_shift, dtype=np.float64).copy()
    G = S.shape[0]
    xs, ys = [], []
    for (i, j), v in memo._dict.items():
        if i >= G or j >= G:
            continue
        if i == j:
            continue
        xs.append(float(S[i, j]))
        ys.append(float(v))
    meta = {"n_cal": len(xs), "r_before": float("nan"), "r_after": float("nan"), "coef": None}
    if len(xs) < min_pairs:
        # still stamp exacts
        for (i, j), v in memo._dict.items():
            if i < G and j < G:
                S[i, j] = v
        np.fill_diagonal(S, 100.0)
        return S.astype(np.float16), meta

    x = np.asarray(xs, np.float64)
    y = np.asarray(ys, np.float64)
    # design: [1, s, s^2]
    X = np.stack([np.ones_like(x), x, x * x], axis=1)
    # ridge
    lam = 1e-2
    coef = np.linalg.solve(X.T @ X + lam * np.eye(3), X.T @ y)
    meta["coef"] = coef.tolist()
    yhat = X @ coef
    if y.std() > 1e-8 and yhat.std() > 1e-8:
        meta["r_before"] = float(np.corrcoef(x, y)[0, 1])
        meta["r_after"] = float(np.corrcoef(np.clip(yhat, 0, 100), y)[0, 1])

    # apply to full matrix
    s = S.ravel()
    Sh = (coef[0] + coef[1] * s + coef[2] * s * s).reshape(G, G)
    Sh = np.clip(Sh, 0.0, 100.0)
    # overwrite exact known pairs
    for (i, j), v in memo._dict.items():
        if i < G and j < G:
            Sh[i, j] = v
    np.fill_diagonal(Sh, 100.0)
    # lightly symmetrize unknown cells for MBR stability
    unknown = np.ones((G, G), dtype=bool)
    for (i, j) in memo._dict:
        if i < G and j < G:
            unknown[i, j] = False
    sym = 0.5 * (Sh + Sh.T)
    Sh = np.where(unknown & unknown.T, sym, Sh)
    np.fill_diagonal(Sh, 100.0)
    return Sh.astype(np.float16), meta


def build_or_load_hybrid(
    bin_pics: np.ndarray,
    S_shift: np.ndarray,
    memo: ExactPairOCFMemo,
    *,
    cache_path: Path | None = None,
    force: bool = False,
) -> tuple[np.ndarray, dict]:
    path = Path(cache_path) if cache_path else HYBRID_PATH
    if path.exists() and not force:
        z = np.load(path, allow_pickle=True)
        meta = {k: z[k].item() if z[k].shape == () else z[k] for k in z.files if k != "S_hybrid"}
        # json-friendly
        meta2 = {}
        for k, v in meta.items():
            try:
                meta2[k] = v.tolist() if hasattr(v, "tolist") else (float(v) if np.ndim(v) == 0 else v)
            except Exception:
                meta2[k] = str(v)
        return np.asarray(z["S_hybrid"]), meta2
    S_h, meta = calibrate_hybrid_ocf(S_shift, memo)
    np.savez_compressed(path, S_hybrid=S_h, **{k: np.asarray(v) if not isinstance(v, (list, dict)) else np.array(v, dtype=object) for k, v in meta.items() if k != "coef"}, coef=np.asarray(meta.get("coef") or [0, 1, 0], np.float64))
    return S_h, meta


def csls_debias(Z: np.ndarray, *, beta: float, hub_means: np.ndarray | None = None) -> np.ndarray:
    """Inductive CSLS hubness: subtract β · class hubness (train-OOF column means)."""
    Z = np.asarray(Z, dtype=np.float32)
    if beta <= 0:
        return Z
    if hub_means is None:
        hub_means = Z.mean(axis=0)
    return (Z - float(beta) * hub_means[None, :]).astype(np.float32)


def row_zscore(L: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = L.mean(axis=-1, keepdims=True)
    sd = L.std(axis=-1, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    return ((L - mu) / sd).astype(np.float32)


def huber_pool_trials(Xs: list[np.ndarray], *, thresh: float = 2.5) -> np.ndarray:
    """Downweight outlier trials (>thresh σ from median) within a multi-trial sample."""
    if len(Xs) == 1:
        return Xs[0].astype(np.float32)
    stack = np.stack(Xs, 0).astype(np.float32)  # (T, D)
    med = np.median(stack, axis=0, keepdims=True)
    dist = np.linalg.norm(stack - med, axis=1)
    mad = np.median(np.abs(dist - np.median(dist))) + 1e-6
    z = (dist - np.median(dist)) / (1.4826 * mad)
    w = np.where(z > thresh, 1.0 / (1.0 + (z - thresh) ** 2), 1.0).astype(np.float32)
    w = w / w.sum()
    return (w[:, None] * stack).sum(0).astype(np.float32)
