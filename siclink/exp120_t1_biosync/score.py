"""Exact PNG OCF scorer matching exp99 tau_proof (Sinkhorn + hi_res vs pictures)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from siclink.exp99_t1_cal.audit import hi_res, posterior
from src.ocf.score import score as ocf_score

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
CACHE = ROOT / ".cache_tmp/exp120_t1_biosync"
RUNS = ROOT / "runs"


class ExactFoldScorer:
    """Disk-memoized exact OCF: hi_res(code[pred]) vs pictures[gt]."""

    def __init__(self, fold: int, unseen: np.ndarray):
        self.fold = int(fold)
        self.unseen = np.asarray(unseen, np.int64)
        CACHE.mkdir(parents=True, exist_ok=True)
        mp = CACHE / f"exact_memo_f{fold}.npy"
        self.memo = np.load(mp) if mp.exists() else np.full((340, 340), np.nan, np.float64)
        imgs = np.load(ROOT / "data/official_dataset/train/pictures.npz")["images"][self.unseen]
        codes = np.load(RUNS / "exp56_render_transfer/mapping.npz")["code"][self.unseen]
        self.pix = hi_res(codes).astype(np.float32) / 255.0
        self.gt = (imgs >= 128).astype(np.float32)
        rng = np.random.default_rng(3416 + fold)
        self.perms = (rng.permutation(340), rng.permutation(340))

    def save(self) -> None:
        np.save(CACHE / f"exact_memo_f{self.fold}.npy", self.memo)

    def decode(self, L: np.ndarray, util: np.ndarray, tau: float, mouse_i: int) -> np.ndarray:
        perm = self.perms[mouse_i]
        p = posterior(np.asarray(L, np.float32)[perm], float(tau))
        return (p @ util.T).argmax(1)[np.argsort(perm)]

    def score_pred(self, pred: np.ndarray) -> float:
        pred = np.asarray(pred, np.int64)
        gt = np.arange(340)
        need = ~np.isfinite(self.memo[pred, gt])
        if need.any():
            ii = pred[need]
            jj = gt[need]
            self.memo[ii, jj] = ocf_score(self.pix[ii], self.gt[jj], device="cpu")
        return float(self.memo[pred, gt].mean())

    def score_logits(self, L: np.ndarray, util: np.ndarray, tau: float, mouse_i: int) -> tuple[float, np.ndarray]:
        pred = self.decode(L, util, tau, mouse_i)
        return self.score_pred(pred), pred
