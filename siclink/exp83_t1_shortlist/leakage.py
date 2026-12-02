"""Zero confirmation-gallery leakage and row-permutation asserts."""
from __future__ import annotations

import numpy as np


def assert_disjoint_glyph_sets(discovery: np.ndarray, confirmation_sets: list[np.ndarray]) -> None:
    disc = set(map(int, np.asarray(discovery).ravel()))
    for i, conf in enumerate(confirmation_sets):
        overlap = disc.intersection(map(int, np.asarray(conf).ravel()))
        assert not overlap, f"discovery overlaps confirmation gallery {i}: n={len(overlap)}"


def assert_confirmation_pair_disjoint(gal_a: np.ndarray, gal_b: np.ndarray) -> None:
    overlap = np.intersect1d(gal_a, gal_b)
    assert len(overlap) == 0, f"confirmation galleries overlap n={len(overlap)}"


def assert_permutation_invariance(fn, sessions_posteriors: list[np.ndarray], n_trials: int = 3, seed: int = 83) -> dict:
    """Arm2 outputs must be bit-identical under random per-session row permutations (after inverse-map)."""
    rng = np.random.default_rng(seed)
    base = fn([p.copy() for p in sessions_posteriors])
    for t in range(n_trials):
        perms = []
        permuted = []
        for p in sessions_posteriors:
            perm = rng.permutation(len(p))
            perms.append(perm)
            permuted.append(p[perm])
        out = fn(permuted)
        # map back
        restored = []
        for o, perm in zip(out, perms):
            inv = np.argsort(perm)
            restored.append(o[inv])
        for a, b in zip(base, restored):
            np.testing.assert_array_equal(a, b)
    return {"ok": True, "n_trials": n_trials}
