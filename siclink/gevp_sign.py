"""Deterministic-sign wrapper for the GEVP temporal filters (new scripts only).

`scripts.exp50_temporal_filters.time_components` returns `scipy.linalg.eigh` eigenvectors, whose signs
depend on the scipy/LAPACK build: scipy 1.13.1 (venv `siclink-bci`, used for the shipped EXP121/EXP122
T2 refit) and scipy 1.17.1 (venv `siclink`) disagree on ~40 % of (unit, component) signs. Anything trained
on GEVP features then fails to reproduce across environments.

`time_components_signed` flips each (unit, component) column so its largest-|.| entry is positive, which
makes the output independent of the eigh sign convention. It does NOT reproduce the shipped outputs (those
used raw scipy-1.13 signs): rebuild shipped T2 packages in the `siclink-bci` venv, and use this helper only
in new experiments that train their own models.
"""
from __future__ import annotations

import numpy as np

from scripts.exp50_temporal_filters import time_components


def canonical_sign(filt: np.ndarray) -> np.ndarray:
    """filt (U, k, c) -> same with each [u, :, j] flipped so its max-|.| entry is positive."""
    f = np.asarray(filt)
    idx = np.abs(f).argmax(1)                                    # (U, c)
    peak = np.take_along_axis(f, idx[:, None, :], axis=1)[:, 0]  # (U, c)
    sign = np.where(peak < 0, -1, 1).astype(f.dtype)
    return f * sign[:, None, :]


def time_components_signed(days, task):
    return canonical_sign(time_components(days, task))
