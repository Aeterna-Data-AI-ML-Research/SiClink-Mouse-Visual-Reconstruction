"""Unit tests for src/siclink (demo dataset)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import (
    apply_vst,
    count_matrix,
    iter_blocks,
    load_pictures,
    multi_resolution_features,
)
from siclink.metrics import equal_mean, eval_ocf_uint8, float_to_uint8_png_pixels
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths
from siclink.validation import build_fold_protocol, make_fold_splits

assert ALLOW_KAGGLE_SUBMIT is False


@pytest.fixture(scope="module")
def demo_root():
    paths = load_paths(ROOT)
    assert (paths.demo / "catalog.json").exists()
    return paths.demo


def test_count_matrix_shapes(demo_root):
    blocks = iter_blocks(demo_root, split="train")
    assert blocks
    b = blocks[0]
    raw = count_matrix(b, bin_ms=10, binary=False, average_trials=True)
    binry = count_matrix(b, bin_ms=10, binary=True, average_trials=True)
    assert raw.shape[0] == len(b)
    assert raw.shape == binry.shape
    assert raw.shape[1] == b.n_units * 25
    assert binry.max() <= 1.0 + 1e-6


def test_vst_monotonic():
    x = np.array([[0.0, 1.0, 4.0]], dtype=np.float32)
    y = apply_vst(x, "anscombe")
    assert y.shape == x.shape
    assert y[0, 2] > y[0, 1] > y[0, 0]


def test_png_roundtrip_ocf(demo_root):
    pics = load_pictures(demo_root)
    gt = pics[0]
    # Host compares float pred to binarized ref; a crisp binary glyph should score ~100
    crisp = ((gt >= 128) * 255).astype(np.uint8)
    pred_f = crisp.astype(np.float32) / 255.0
    u8 = float_to_uint8_png_pixels(pred_f)[0]
    scores = eval_ocf_uint8(u8, crisp, device="cpu")
    assert scores.shape == (1,)
    assert float(scores[0]) > 90.0
    black = np.zeros_like(crisp)
    s0 = float(eval_ocf_uint8(black, crisp, device="cpu")[0])
    assert s0 < 5.0
    # Anti-aliased originals vs binarized refs are imperfect by design of OCF inputs
    s_aa = float(eval_ocf_uint8(gt, gt, device="cpu")[0])
    assert s_aa >= s0



def test_equal_mean():
    assert equal_mean(10, 20, 30) == 20.0


def test_fold_splits_demo(demo_root):
    pics = load_pictures(demo_root)
    folds = make_fold_splits(pics, seed=0)
    assert len(folds) == 4
    # unseen disjoint across folds when possible
    all_unseen = [set(f.unseen_targets.tolist()) for f in folds]
    for i in range(4):
        for j in range(i + 1, 4):
            assert all_unseen[i].isdisjoint(all_unseen[j])


def test_fold_protocol_demo(demo_root):
    proto = build_fold_protocol(demo_root, fold=0, seed=0)
    assert proto["fold"] == 0
    assert "val_s1" in proto and "val_s2" in proto and "val_s3" in proto
    assert proto["demo_fallback"] is True
    feats = multi_resolution_features(next(iter(proto["blocks"].values())), transform="anscombe")
    assert feats.ndim == 2 and feats.shape[0] > 0
