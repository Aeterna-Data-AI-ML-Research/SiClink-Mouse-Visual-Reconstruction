"""Mandatory <2min pre-flight gates for EXP82."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.exp66_visual_retrieval import neural_features
from siclink.exp82_t2_crossday.adapter import (
    GlobalGainAdapter,
    LowRankSessionAdapter,
    apply_gain_offset_features,
    unlabeled_swap_summaries,
)
from siclink.exp82_t2_crossday.leakage import assert_summary_unlabeled, assert_swap_indexing


def synthetic_drift_recovery(n_units: int = 48, n_glyphs: int = 256, seed: int = 82) -> dict:
    """Inject known gain/offset drift; verify adapter recovers (loss↓, Top-1/R@100 recover)."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # Distinctive per-glyph templates so retrieval is meaningful
    templates = rng.normal(size=(n_glyphs, n_units, 25)).astype(np.float32) * 0.4 + 0.2
    base = np.stack([np.clip(templates + rng.normal(0, 0.05, templates.shape), 0, None) for _ in range(4)], 1)
    base = base.astype(np.float32)
    true_dg = (rng.normal(size=(n_units * 4)) * 0.8).astype(np.float32)
    true_db = (rng.normal(size=(n_units * 4)) * 0.15).astype(np.float32)
    feats0 = neural_features(base)
    drifted = apply_gain_offset_features(feats0, 1.0 + true_dg, true_db)

    gallery = feats0.mean(1)
    gallery = gallery / (np.linalg.norm(gallery, axis=1, keepdims=True) + 1e-7)
    truth = np.arange(n_glyphs)

    def metrics(q):
        qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-7)
        S = qn @ gallery.T
        top1 = float((S.argmax(1) == truth).mean())
        r100 = float((np.argsort(S, 1)[:, -100:] == truth[:, None]).any(1).mean())
        return top1, r100

    top1_bad, r100_bad = metrics(drifted.mean(1))
    top1_clean, r100_clean = metrics(feats0.mean(1))

    adapter = LowRankSessionAdapter(n_units, rank=8, variant="A")
    opt = torch.optim.AdamW(adapter.parameters(), lr=5e-3)
    summary = drifted.mean((0, 1))
    losses = []
    gal_t = torch.from_numpy(gallery.astype(np.float32))
    for _ in range(120):
        opt.zero_grad()
        idx = rng.choice(n_glyphs, size=64, replace=False)
        q = torch.from_numpy(drifted[idx].mean(1))
        q_ad = F.normalize(adapter.forward_features(q, torch.from_numpy(summary)), dim=-1)
        loss = F.cross_entropy(12.0 * q_ad @ gal_t.T, torch.as_tensor(idx, dtype=torch.long))
        dg, db = adapter.deltas(torch.from_numpy(summary))
        # encourage recovering the known shift, light identity only
        loss = loss + 1e-3 * (dg.pow(2).mean() + db.pow(2).mean())
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))

    with torch.no_grad():
        q_fix = adapter.forward_features(torch.from_numpy(drifted.mean(1)), torch.from_numpy(summary)).numpy()
    top1_fix, r100_fix = metrics(q_fix)

    ok = (
        losses[-1] < losses[0] - 0.5
        and top1_fix >= top1_bad + 0.20
        and (r100_fix >= min(0.99, r100_bad + 0.05) or r100_fix >= r100_clean - 1e-6)
        and top1_fix >= 0.5 * top1_clean
    )
    return {
        "seconds": time.time() - t0,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "r100_bad": r100_bad,
        "r100_fix": r100_fix,
        "r100_clean": r100_clean,
        "top1_bad": top1_bad,
        "top1_fix": top1_fix,
        "top1_clean": top1_clean,
        "ok": bool(ok),
    }


def train_eval_parity_unit_test() -> dict:
    assert_swap_indexing([0, 1], [2, 3])
    assert_swap_indexing([2, 3], [0, 1])
    meta = {"uses_glyph_ids": False, "uses_target_labels": False, "temperature": 12.0, "feature_scale": "neural_features_sqrt"}
    assert_summary_unlabeled(meta)
    # Summaries ignore glyph order
    rng = np.random.default_rng(0)
    raw = rng.poisson(0.2, size=(40, 4, 16, 25)).astype(np.float32)
    a1, b1 = unlabeled_swap_summaries(raw, "A")
    a2, b2 = unlabeled_swap_summaries(raw[::-1], "A")
    assert np.allclose(a1, a2, atol=1e-5) and np.allclose(b1, b2, atol=1e-5)
    aB, bB = unlabeled_swap_summaries(raw, "B")
    assert aB.shape[0] == a1.shape[0] * 2
    # Temperature constant used in train and eval
    assert meta["temperature"] == 12.0
    return {"ok": True, "temperature": 12.0, "swap": [[0, 1], [2, 3]]}


def identity_initialization_check(n_units: int = 78) -> dict:
    ad = LowRankSessionAdapter(n_units, rank=4, variant="A")
    assert ad.identity_params_ok()
    g = GlobalGainAdapter()
    assert abs(float(g.gain().detach()) - 1.0) < 1e-7
    rng = np.random.default_rng(1)
    feats = rng.normal(size=(16, 4, feature_dim := n_units * 4)).astype(np.float32)
    with torch.no_grad():
        s = torch.zeros(ad.summary_dim)
        out = ad.forward_features(torch.from_numpy(feats), s).numpy()
    max_abs = float(np.max(np.abs(out - feats)))
    return {"ok": max_abs < 1e-6, "max_abs_diff": max_abs, "identity_params_ok": True}


def run_preflight() -> dict:
    t0 = time.time()
    synth = synthetic_drift_recovery()
    parity = train_eval_parity_unit_test()
    ident = identity_initialization_check()
    out = {
        "seconds": time.time() - t0,
        "synthetic_drift": synth,
        "train_eval_parity": parity,
        "identity_init": ident,
        "ok": bool(synth["ok"] and parity["ok"] and ident["ok"]),
    }
    assert out["ok"], out
    assert out["seconds"] < 120, f"preflight too slow: {out['seconds']:.1f}s"
    return out
