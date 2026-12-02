"""Zero target-day label leakage asserts for EXP82."""
from __future__ import annotations

from typing import Iterable


def assert_no_target_labels(used_label_keys: Iterable[tuple], target_day_key: tuple, context: str = "") -> None:
    """Fail if any (mouse, session, glyph) label from the outer target day enters adaptation/HP."""
    bad = [k for k in used_label_keys if k[:2] == target_day_key[:2]]
    assert not bad, f"target-day label leakage ({context}): {bad[:5]} n={len(bad)}"


def assert_summary_unlabeled(summary_meta: dict) -> None:
    assert summary_meta.get("uses_glyph_ids") is False
    assert summary_meta.get("uses_target_labels") is False


def assert_swap_indexing(fit_reps: list[int], score_reps: list[int]) -> None:
    assert set(fit_reps).isdisjoint(set(score_reps))
    assert sorted(fit_reps + score_reps) == [0, 1, 2, 3]
