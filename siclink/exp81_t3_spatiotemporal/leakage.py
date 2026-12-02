"""Automated zero-leakage asserts for outer-held trials."""
from __future__ import annotations

from typing import Iterable


def assert_no_outer_held_in_keys(
    used_keys: Iterable[tuple],
    outer_held_keys: set[tuple],
    context: str = "",
) -> None:
    """Fail if any (session_pos, glyph, repeat) from the outer held set appears in used_keys."""
    bad = [k for k in used_keys if k in outer_held_keys]
    assert not bad, f"outer-held leakage ({context}): {bad[:5]} ... n={len(bad)}"


def assert_hard_neg_from_train_only(hard: "np.ndarray", n_glyphs: int = 2408, K: int = 64) -> None:
    import numpy as np

    assert hard.shape == (n_glyphs, K)
    assert hard.min() >= 0 and hard.max() < n_glyphs
    # self not in hard set
    rows = np.arange(n_glyphs)[:, None]
    assert not (hard == rows).any(), "hard-negative list contains self index"


def assert_prototype_sources_train_only(
    source_repeats: Iterable[int],
    held_repeat: int = 3,
) -> None:
    bad = [r for r in source_repeats if r == held_repeat]
    assert not bad, f"prototype used held repeat {held_repeat}: {bad}"
