"""6-slot Pareto keep/kill gate."""
from __future__ import annotations

import numpy as np

from siclink.paired_gate import paired_sample_bootstrap_z


def keep_kill(
    scores_new: np.ndarray,
    scores_base: np.ndarray,
    *,
    fold_deltas: list[float] | None = None,
    confirm_deltas: list[float] | None = None,
    delta_min: float = 0.15,
    z_min: float = 2.0,
    worst_floor: float = -0.30,
    seed: int = 952,
) -> dict:
    """Keep iff Δ>=delta_min, z>=z_min, confirm mean Δ>0, worst-fold >= worst_floor."""
    a = np.asarray(scores_new, np.float64).ravel()
    b = np.asarray(scores_base, np.float64).ravel()
    delta = float(a.mean() - b.mean())
    z = paired_sample_bootstrap_z(a, b, seed=seed)
    zg = float(z["z"])
    folds = list(fold_deltas or [delta])
    confirm = list(confirm_deltas or folds[1:] or folds)
    worst = float(min(folds)) if folds else delta
    confirm_mean = float(np.mean(confirm)) if confirm else delta
    kept = (
        delta >= delta_min
        and zg >= z_min
        and confirm_mean > 0
        and worst >= worst_floor
    )
    return dict(
        delta=delta,
        z_grouped=zg,
        confirm_mean_delta=confirm_mean,
        worst_fold_delta=worst,
        kept=bool(kept),
    )
