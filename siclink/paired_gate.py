"""Paired per-sample bootstrap z-gate (replaces broken N=2 fold-std z)."""
from __future__ import annotations

import numpy as np

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def paired_sample_bootstrap_z(
    ocf_cand: np.ndarray,
    ocf_base: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """z = mean(d) / se_boot(mean(d)) with d_i = cand_i - base_i (paired)."""
    c = np.asarray(ocf_cand, np.float64).ravel()
    b = np.asarray(ocf_base, np.float64).ravel()
    assert c.shape == b.shape and len(c) > 1
    d = c - b
    mean = float(d.mean())
    rng = np.random.default_rng(seed)
    n = len(d)
    boots = np.empty(n_boot, np.float64)
    for i in range(n_boot):
        boots[i] = d[rng.integers(0, n, size=n)].mean()
    se = float(boots.std(ddof=1))
    z = mean / max(se, 1e-12)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "delta_mean": mean,
        "z": float(z),
        "se_boot": se,
        "ci95": [float(lo), float(hi)],
        "n": int(n),
        "n_boot": int(n_boot),
    }


def slot_gate(
    *,
    ocf_cand_fold0: np.ndarray,
    ocf_base_fold0: np.ndarray,
    ocf_cand_fold1: np.ndarray,
    ocf_base_fold1: np.ndarray,
    min_delta: float = 0.20,
    min_z: float = 2.5,
) -> dict:
    """Keep iff Δ_fold0>=0, Δ_fold1>0, Δ_mean>=min_delta, paired_z>=min_z on concat."""
    d0 = float(np.mean(ocf_cand_fold0) - np.mean(ocf_base_fold0))
    d1 = float(np.mean(ocf_cand_fold1) - np.mean(ocf_base_fold1))
    cand = np.concatenate([np.asarray(ocf_cand_fold0, np.float64), np.asarray(ocf_cand_fold1, np.float64)])
    base = np.concatenate([np.asarray(ocf_base_fold0, np.float64), np.asarray(ocf_base_fold1, np.float64)])
    boot = paired_sample_bootstrap_z(cand, base)
    keep = bool(
        d0 >= 0.0
        and d1 > 0.0
        and boot["delta_mean"] >= float(min_delta)
        and boot["z"] >= float(min_z)
    )
    return {
        "keep": keep,
        "delta_fold0": d0,
        "delta_fold1": d1,
        "delta_mean": boot["delta_mean"],
        "paired_z": boot["z"],
        "n": boot["n"],
        "ci95": boot["ci95"],
        "mean_cand": float(cand.mean()),
        "mean_base": float(base.mean()),
    }
