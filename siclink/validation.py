"""Deterministic 4-fold multi-task OOF protocol with demo mini-split fallback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .features import BlockData, iter_blocks, load_pictures
from .paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

N_FOLDS = 4
N_GLYPHS_OFFICIAL = 2748
N_UNSEEN_PER_FOLD = 340  # matches Task1 cardinality per session×mouse aggregate design


@dataclass
class FoldSplit:
    fold: int
    unseen_targets: np.ndarray  # glyph ids for Val-S1
    seen_targets: np.ndarray
    heldout_session: str  # for Val-S2
    train_sessions: list[str]
    meta: dict[str, Any]


def _glyph_complexity_features(images: np.ndarray) -> np.ndarray:
    """Ink density + coarse PCA of glyphs for stratification."""
    imgs = images.astype(np.float32) / 255.0
    ink = imgs.mean(axis=(1, 2))
    # cheap 8-D PCA via randomized SVD on centered flattened glyphs
    x = imgs.reshape(len(imgs), -1)
    x = x - x.mean(0, keepdims=True)
    # subsample pixels for speed
    rng = np.random.default_rng(0)
    pix = rng.choice(x.shape[1], size=min(512, x.shape[1]), replace=False)
    xs = x[:, pix]
    try:
        u, s, vt = np.linalg.svd(xs, full_matrices=False)
        pcs = u[:, : min(8, u.shape[1])] * s[: min(8, len(s))]
    except np.linalg.LinAlgError:
        pcs = np.zeros((len(imgs), 8), dtype=np.float64)
    return np.concatenate([ink[:, None], pcs], axis=1)


def _cluster_labels(feat: np.ndarray, n_clusters: int = 8) -> np.ndarray:
    from sklearn.cluster import KMeans

    k = int(min(n_clusters, max(1, len(feat))))
    if k == 1:
        return np.zeros(len(feat), dtype=np.int64)
    km = KMeans(n_clusters=k, random_state=0, n_init=10)
    return km.fit_predict(feat)


def make_fold_splits(
    images: np.ndarray,
    *,
    n_folds: int = N_FOLDS,
    n_unseen: int | None = None,
    seed: int = 0,
) -> list[FoldSplit]:
    """Character-grouped folds. Auto-scales unseen count on tiny demo banks."""
    n_glyphs = len(images)
    if n_unseen is None:
        if n_glyphs >= N_GLYPHS_OFFICIAL:
            n_unseen = N_UNSEEN_PER_FOLD
        else:
            # demo: leave ~25% unseen, at least 1 if possible
            n_unseen = max(1, n_glyphs // 4) if n_glyphs >= 4 else max(0, n_glyphs // 2)

    feat = _glyph_complexity_features(images)
    clusters = _cluster_labels(feat, n_clusters=min(8, max(1, n_glyphs // 2)))
    rng = np.random.default_rng(seed)

    # stratified assignment of glyphs to folds for unseen sets (disjoint)
    order_by_cluster: list[int] = []
    for c in sorted(np.unique(clusters)):
        idx = np.where(clusters == c)[0]
        order_by_cluster.extend(rng.permutation(idx).tolist())
    order = np.asarray(order_by_cluster, dtype=np.int64)

    # Take n_folds * n_unseen glyphs for OOF unseen pool when possible
    need = n_folds * max(n_unseen, 0)
    if need > n_glyphs:
        n_unseen = max(0, n_glyphs // n_folds)
        need = n_folds * n_unseen

    unseen_pool = order[:need]
    sessions = [f"session{i}" for i in range(1, 5)]

    folds: list[FoldSplit] = []
    for f in range(n_folds):
        if n_unseen == 0:
            unseen = np.array([], dtype=np.int64)
        else:
            unseen = unseen_pool[f * n_unseen : (f + 1) * n_unseen]
        seen = np.setdiff1d(np.arange(n_glyphs), unseen, assume_unique=False)
        # Fold 0 holds out session4 (Task2 analogue); Fold 1 → session3, etc.
        held = sessions[3 - (f % 4)]
        train_sess = [s for s in sessions if s != held]
        # demo may only have session1 — handled by callers checking available sessions
        folds.append(
            FoldSplit(
                fold=f,
                unseen_targets=np.asarray(unseen, dtype=np.int64),
                seen_targets=np.asarray(seen, dtype=np.int64),
                heldout_session=held,
                train_sessions=train_sess,
                meta={
                    "n_glyphs": n_glyphs,
                    "n_unseen": int(len(unseen)),
                    "n_seen": int(len(seen)),
                    "clusters": int(len(np.unique(clusters))),
                },
            )
        )
    return folds


@dataclass
class SampleRef:
    mouse: str
    session: str
    target: int
    sample_index: int  # within block
    block_key: str
    n_trials: int
    sample_id: str


def index_train_blocks(root) -> dict[str, BlockData]:
    blocks = iter_blocks(root, split="train")
    return {f"{b.mouse}/{b.session}": b for b in blocks}


def list_sample_refs(block: BlockData) -> list[SampleRef]:
    n_trials = block.n_trials_per_sample()
    out = []
    for i in range(len(block)):
        tgt = int(block.targets[i]) if block.targets is not None else -1
        out.append(
            SampleRef(
                mouse=block.mouse,
                session=block.session,
                target=tgt,
                sample_index=i,
                block_key=f"{block.mouse}/{block.session}",
                n_trials=int(n_trials[i]),
                sample_id=str(block.sample_ids[i]),
            )
        )
    return out


def build_fold_protocol(
    root,
    fold: int,
    *,
    seed: int = 0,
) -> dict[str, Any]:
    """Materialize Val-S1/S2/S3 sample index lists for one fold (train blocks only).

    Official semantics (when 4 sessions × 4 repeats exist):
      - Val-S1: unseen targets, pool trials across train sessions
      - Val-S2: seen targets on held-out session (4 trials grouped)
      - Val-S3: hold out 1 of 4 repeats on each train session for seen targets

    Demo fallback: uses whatever sessions/repeats exist; may omit empty tasks.
    """
    pictures = load_pictures(root)
    splits = make_fold_splits(pictures, seed=seed)
    split = splits[fold]
    blocks = index_train_blocks(root)
    available_sessions = sorted({b.session for b in blocks.values()})
    held = split.heldout_session if split.heldout_session in available_sessions else (
        available_sessions[-1] if available_sessions else split.heldout_session
    )
    train_sessions = [s for s in available_sessions if s != held] or list(available_sessions)

    # Map (mouse, session, target) -> list of SampleRef (the 4 repeats as separate samples in train)
    by_mst: dict[tuple[str, str, int], list[SampleRef]] = {}
    for key, block in blocks.items():
        if block.targets is None:
            continue
        for ref in list_sample_refs(block):
            by_mst.setdefault((ref.mouse, ref.session, ref.target), []).append(ref)

    mice = sorted({b.mouse for b in blocks.values()})
    val_s1: list[dict[str, Any]] = []
    val_s2: list[dict[str, Any]] = []
    val_s3: list[dict[str, Any]] = []
    train_fit: list[dict[str, Any]] = []

    unseen = set(int(x) for x in split.unseen_targets)
    seen = set(int(x) for x in split.seen_targets)

    for mouse in mice:
        for tgt in sorted(unseen):
            # Val-S1: gather all train-session samples for this glyph
            members = []
            for sess in train_sessions:
                members.extend(by_mst.get((mouse, sess, tgt), []))
            if members:
                val_s1.append({"mouse": mouse, "target": tgt, "members": members, "task": "S1"})

        for tgt in sorted(seen):
            # Val-S2: held-out session members (expect up to 4 single-trial samples)
            m2 = by_mst.get((mouse, held, tgt), [])
            if m2:
                val_s2.append({"mouse": mouse, "target": tgt, "session": held, "members": m2, "task": "S2"})

            # Val-S3 + train_fit on train sessions
            for sess in train_sessions:
                reps = by_mst.get((mouse, sess, tgt), [])
                if not reps:
                    continue
                # deterministic holdout of last repeat index after stable sort by sample_id
                reps_sorted = sorted(reps, key=lambda r: r.sample_id)
                if len(reps_sorted) == 1:
                    # demo: use same sample for S3 proxy only if >=2 glyphs; keep for fit too carefully
                    val_s3.append(
                        {"mouse": mouse, "target": tgt, "session": sess, "members": reps_sorted, "task": "S3"}
                    )
                    # still allow fit on it for demo smoke (with leakage warning in meta)
                    train_fit.append(
                        {"mouse": mouse, "target": tgt, "session": sess, "members": reps_sorted, "task": "FIT"}
                    )
                else:
                    hold = reps_sorted[-1]
                    fit_m = reps_sorted[:-1]
                    val_s3.append(
                        {"mouse": mouse, "target": tgt, "session": sess, "members": [hold], "task": "S3"}
                    )
                    train_fit.append(
                        {"mouse": mouse, "target": tgt, "session": sess, "members": fit_m, "task": "FIT"}
                    )

    return {
        "fold": fold,
        "split": split,
        "heldout_session": held,
        "train_sessions": train_sessions,
        "available_sessions": available_sessions,
        "blocks": blocks,
        "pictures": pictures,
        "val_s1": val_s1,
        "val_s2": val_s2,
        "val_s3": val_s3,
        "train_fit": train_fit,
        "demo_fallback": len(pictures) < N_GLYPHS_OFFICIAL or len(available_sessions) < 4,
    }


def sample_dynamic_trial_pool(
    members: list[SampleRef],
    T: int,
    rng: np.random.Generator,
) -> list[SampleRef]:
    """Sample up to T members with replacement if needed from available fit repeats."""
    if not members:
        return []
    if len(members) >= T:
        idx = rng.choice(len(members), size=T, replace=False)
        return [members[i] for i in idx]
    idx = rng.choice(len(members), size=T, replace=True)
    return [members[i] for i in idx]


def make_inner_calib(
    seen_targets: np.ndarray,
    *,
    n_calib: int = 160,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Hold out ``n_calib`` seen glyphs for Inner-Calib (early stop / post / ensemble).

    Gradients must use only the returned fit set — never Val-S1/S2/S3.
    """
    rng = np.random.default_rng(seed)
    seen = np.asarray(seen_targets, dtype=np.int64)
    n_calib = int(min(n_calib, max(1, len(seen) // 8)))
    calib = np.sort(rng.choice(seen, size=n_calib, replace=False))
    fit = np.setdiff1d(seen, calib, assume_unique=False)
    return fit, calib
