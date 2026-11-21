"""Tests for pairwise Soft-IoU / MBR helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.ocf_approx import mbr_select, softmax_np, zscore_logits
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def test_zscore_logits_rowwise():
    x = np.array([[1.0, 2.0, 3.0], [10.0, 10.0, 10.0]], dtype=np.float32)
    z = zscore_logits(x)
    assert z.shape == x.shape
    assert abs(z[0].mean()) < 1e-5
    assert abs(z[1].std()) < 1e-5  # constant row → std fallback


def test_mbr_prefers_consensus():
    # 3-class; posterior on 0 and 1; S says 1 agrees with both
    S = np.array(
        [
            [100, 80, 10],
            [80, 100, 10],
            [10, 10, 100],
        ],
        dtype=np.float32,
    )
    logits = np.array([[2.0, 1.5, -5.0]], dtype=np.float32)
    pred = mbr_select(logits, S, tau=1.0, top_m=3)
    assert pred.shape == (1,)
    assert int(pred[0]) in (0, 1)


def test_softmax_tau():
    logits = np.array([[0.0, 1.0, 2.0]], dtype=np.float32)
    p = softmax_np(logits, tau=1.0)
    assert abs(p.sum() - 1.0) < 1e-5
    assert p[0, 2] > p[0, 0]
