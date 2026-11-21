"""Tests for exp01_v2 losses / encoder / leak-free calib split."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.losses import OrientedContourLoss, soft_iou
from siclink.models.exp01_v2 import Exp01V2BiEncoder, Exp01V2Config, apply_train_augs
from siclink.paths import ALLOW_KAGGLE_SUBMIT
from siclink.validation import make_inner_calib

assert ALLOW_KAGGLE_SUBMIT is False


def test_allow_submit_false():
    assert ALLOW_KAGGLE_SUBMIT is False


def test_oriented_contour_loss_shapes():
    loss = OrientedContourLoss()
    logits = torch.randn(4, 1, 43, 38)
    tgt = (torch.rand(4, 1, 43, 38) > 0.7).float()
    v = loss(logits, tgt)
    assert v.ndim == 0
    assert torch.isfinite(v)


def test_soft_iou_perfect():
    a = torch.ones(2, 1, 8, 8)
    assert float(soft_iou(a, a)) > 0.99


def test_biencoder_forward_and_budget():
    cfg = Exp01V2Config(n_units=78, dropout=0.3)
    model = Exp01V2BiEncoder(cfg)
    assert model.count_params() < 800_000
    trials = torch.randn(2, 3, 78, 50)
    crops = torch.zeros(16, 1, 43, 38)
    crops[:, :, 10:30, 10:25] = 1.0
    out = model(trials, glyph_bank=crops)
    assert out["z"].shape == (2, cfg.d_trial)
    assert out["logits_crop"].shape == (2, 1, 43, 38)
    assert out["ret_logits"].shape == (2, 16)


def test_augs_preserve_shape():
    x = torch.randn(4, 2, 32, 50)
    y = apply_train_augs(x)
    assert y.shape == x.shape


def test_inner_calib_disjoint():
    seen = np.arange(2408)
    fit, calib = make_inner_calib(seen, n_calib=160, seed=0)
    assert len(calib) == 160
    assert len(fit) == 2408 - 160
    assert len(np.intersect1d(fit, calib)) == 0
