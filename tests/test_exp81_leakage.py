"""Unit tests: outer-held trials never enter prototypes or hard-negative mining."""
from __future__ import annotations

import numpy as np

from siclink.exp81_t3_spatiotemporal.data import mine_hard_negatives_train_only
from siclink.exp81_t3_spatiotemporal.leakage import (
    assert_hard_neg_from_train_only,
    assert_no_outer_held_in_keys,
    assert_prototype_sources_train_only,
)


def test_hard_neg_shape_and_no_self():
    rng = np.random.default_rng(0)
    train = rng.poisson(0.3, size=(3, 64, 3, 8, 25)).astype(np.float32)
    hard = mine_hard_negatives_train_only(train, K=8, seed=1)
    assert_hard_neg_from_train_only(hard, n_glyphs=64, K=8)


def test_outer_held_keys_blocked():
    outer = {(0, 1, 3), (1, 2, 3)}
    used = {(0, 1, 0), (0, 1, 1), (0, 1, 2)}
    assert_no_outer_held_in_keys(used, outer, context="prototypes")
    try:
        assert_no_outer_held_in_keys(used | {(0, 1, 3)}, outer, context="prototypes")
        raised = False
    except AssertionError:
        raised = True
    assert raised


def test_prototype_repeats_exclude_held():
    assert_prototype_sources_train_only([0, 1, 2], held_repeat=3)
    try:
        assert_prototype_sources_train_only([0, 1, 3], held_repeat=3)
        raised = False
    except AssertionError:
        raised = True
    assert raised
