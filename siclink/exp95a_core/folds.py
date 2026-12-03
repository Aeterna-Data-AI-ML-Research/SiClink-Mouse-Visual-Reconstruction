"""Exact fold IDs recovered from shipped exp50/exp70 artifacts (sklearn-free)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from siclink.paths import find_repo_root

REPO = find_repo_root()
CACHE = REPO / ".cache_tmp" / "exp95a_core"
FOLD_HELD = {0: "session4", 1: "session3", 2: "session2", 3: "session1"}


@dataclass
class FoldIds:
    fold: int
    seen: np.ndarray
    unseen: np.ndarray
    heldout_session: str
    train_sessions: list[str]


def load_fold_ids(fold: int) -> FoldIds:
    path = CACHE / f"fold{fold}_ids.npz"
    if not path.exists():
        # rebuild from exp50 T2 truth
        z = np.load(REPO / "runs/exp50_reliable_time" / f"t2_0.75_f{fold}_mice1.npz")
        seen = z["truth"].astype(np.int64)
        if len(seen) != 2408:
            seen = seen[:2408]
        unseen = np.setdiff1d(np.arange(2748), seen)
        assert len(seen) == 2408 and len(unseen) == 340
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, seen=seen, unseen=unseen)
    z = np.load(path)
    held = FOLD_HELD[fold]
    train = [f"session{i}" for i in range(1, 5) if f"session{i}" != held]
    return FoldIds(
        fold=fold,
        seen=z["seen"].astype(np.int64),
        unseen=z["unseen"].astype(np.int64),
        heldout_session=held,
        train_sessions=train,
    )


def patch_validation_folds():
    """Monkeypatch make_fold_splits to return artifact-exact IDs (no sklearn)."""
    import siclink.validation as V

    def make_fold_splits(images, *, n_folds=4, n_unseen=None, seed=0):
        del images, n_folds, n_unseen, seed
        out = []
        for f in range(4):
            ids = load_fold_ids(f)
            out.append(
                V.FoldSplit(
                    fold=f,
                    unseen_targets=ids.unseen,
                    seen_targets=ids.seen,
                    heldout_session=ids.heldout_session,
                    train_sessions=ids.train_sessions,
                    meta={"source": "exp95a_artifact_ids"},
                )
            )
        return out

    V.make_fold_splits = make_fold_splits
    return make_fold_splits
