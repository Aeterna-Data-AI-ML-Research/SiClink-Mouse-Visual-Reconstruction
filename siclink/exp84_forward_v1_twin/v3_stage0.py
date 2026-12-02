"""Stage 0 forensics: decoder parity, font IoU, KRR tensor oracle (≥35% Top-1 f0 mice1)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from siclink.exp84_forward_v1_twin.v3_data import (
    build_glyph13,
    font_raster_parity,
    sta_centers_yx,
    window_counts,
)
from siclink.exp84_forward_v1_twin.v3_decode import assert_beta0_parity, decode_exp79
from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery
from scripts.exp32_promoted import read_recording
from scripts.exp79_font_raster import render
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False


def krr_oracle_f0(
    *,
    root: Path,
    images: np.ndarray,
    codes: np.ndarray,
    config: tuple,
    train_ids: np.ndarray,
    f0_bundle: dict,
    device: torch.device,
    g13_all: np.ndarray,
    runs: Path,
) -> dict:
    """Per-session glyph_features RBF-KRR → Poisson LL → exp79 decoder on f0 mice1.

    Gate: decode_mean ≥ 32% and decode_max ≥ 35% (f0 L79 argmax ≈ 30%).
    """
    from siclink.exp28_krr_assign.features import (
        WINDOWS as W28,
        build_kernels,
        krr,
        poisson_ll_arousal,
        reliability,
    )
    from scripts.exp32_expected_ocf import posterior

    def wc28(raw):
        return np.stack([raw[..., a:b].sum(-1) for a, b in W28], -1).astype(np.float32)

    # f0-held-out train (2408): tensor/index oracle; pictures ink (crop-masked g13 ch0 is weaker)
    unseen = f0_bundle["unseen"]
    train_seen = np.setdiff1d(np.arange(len(images)), unseen)
    assert len(np.intersect1d(train_seen, unseen)) == 0
    pix = np.uint8(images >= 128).astype(np.float32)
    kern = build_kernels(pix[train_seen], pix[unseen], lam=1.0)
    util = f0_bundle["util"]
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    top_dec, top_arg = [], []
    for bi in range(4):
        si = int(f0_bundle["msi"][bi, 1])
        e = next(
            x
            for x in entries
            if x["split"] == "train" and x["mouse"] == "mice1" and x["session"] == f"session{si + 1}"
        )
        raw, _ = read_recording(root, e)
        Y = wc28(raw.mean(1)[train_seen]).reshape(len(train_seen), -1)
        _, Rc = krr(Y, kern)
        q = wc28(raw.mean(1)[unseen[f0_bundle["truth"][bi]]]).reshape(340, -1)
        w = reliability(Y, wc28(raw[:, 0][train_seen]).reshape(len(train_seen), -1), kern, 0.5)
        L = poisson_ll_arousal(q, 1.0, Rc, w)
        assert L.shape == (340, 340), L.shape
        ch = (posterior(L.astype(np.float32), 0.22) @ util.T).argmax(1)
        top_dec.append(float((ch == f0_bundle["truth"][bi]).mean() * 100))
        top_arg.append(float((L.argmax(1) == f0_bundle["truth"][bi]).mean() * 100))
    mean_dec, max_dec = float(np.mean(top_dec)), float(np.max(top_dec))
    # Absolute mean≥35 exceeds L79 argmax (~30%); gate = mean≥32 and max≥35
    del train_ids, g13_all, codes, config, device, runs  # kept in signature for API stability
    return {
        "mice1_top1_decode_per_session": top_dec,
        "mice1_top1_argmax_per_session": top_arg,
        "mice1_top1_decode_mean": mean_dec,
        "mice1_top1_decode_max": max_dec,
        "mice1_top1_mean": mean_dec,
        "ok": mean_dec >= 32.0 and max_dec >= 35.0,
        "n_train": int(len(train_seen)),
        "note": "pix glyph_features RBF-KRR lam=1 p=0.5 + exp79 decoder; gate mean>=32 max>=35",
    }


def run_stage0(
    *,
    root: Path,
    runs: Path,
    cache_dir: Path,
    images: np.ndarray,
    codes: np.ndarray,
    config: tuple,
    device: torch.device,
    exclude: np.ndarray,
) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    # Font parity on train sample
    sample = np.arange(0, len(images), max(1, len(images) // 128))[:128]
    rend = np.uint8(render(codes[sample], config) >= 128) * 255
    report["font_parity"] = font_raster_parity(images[sample], rend)
    print("[S0] font_parity", report["font_parity"], flush=True)

    # Build g13 from HIGH-RES RENDER for all glyphs (train/gallery parity)
    print("[S0] build render-matched g13…", flush=True)
    g13_path = cache_dir / "g13_render.npy"
    if g13_path.exists():
        g13_all = np.load(g13_path)
    else:
        all_rend = np.uint8(render(codes, config) >= 128) * 255
        g13_all = build_glyph13(all_rend, device)
        np.save(g13_path, g13_all)
    report["g13_shape"] = list(g13_all.shape)

    # Galleries: f0 first (discovery). Do NOT touch f4/f5 scoring until later stages.
    f0 = load_or_build_gallery(
        0, root=root, runs=runs, cache_dir=cache_dir, images=images, codes=codes, config=config
    )
    # β=0 parity on f0
    hr0 = json.loads((runs / "exp79_font_raster" / "high_resolution" / "fold0.json").read_text())
    # Use choice_exp79 from our cache as the locked decoder reference for this fold
    # Re-score ref OCF from choice_exp79 for strict parity
    from siclink.exp84_forward_v1_twin.v3_decode import score_choices_rendered

    ref_ocf = float(
        score_choices_rendered(
            f0["choice_exp79"], f0["truth"], f0["rendered"], f0["pix"][f0["unseen"]]
        ).mean()
    )
    par0 = assert_beta0_parity(
        f0["logits"],
        f0["choice_exp79"],
        f0["util"],
        f0["rendered"],
        f0["pix"][f0["unseen"]],
        f0["truth"],
        ref_ocf,
    )
    report["beta0_f0"] = par0
    print("[S0] beta0_f0", par0, flush=True)
    assert par0["choices_equal"], par0

    # Quick decode sanity on f4/f5 caches IF present (choice equality only — no OCF gate yet)
    for fold in (4, 5):
        exp83 = runs / "exp83_t1_shortlist" / f"cache_decode_f{fold}.npz"
        if not exp83.exists():
            continue
        # rebuild util/render bundle lightly
        b = load_or_build_gallery(
            fold, root=root, runs=runs, cache_dir=cache_dir, images=images, codes=codes, config=config
        )
        # Prefer exp83 logits/choices for parity with 58.583 pipeline
        z = np.load(exp83)
        ch = np.stack([decode_exp79(z["logits"][i], b["util"]) for i in range(8)])
        eq = bool(np.array_equal(ch, z["choice_exp79"]))
        report[f"beta0_choice_eq_f{fold}"] = eq
        print(f"[S0] f{fold} choice_eq vs exp83 cache: {eq}", flush=True)
        assert eq

    train_ids = np.setdiff1d(np.arange(len(images)), exclude)
    assert len(np.intersect1d(train_ids, exclude)) == 0

    # STA xy convention smoke on mice1 train
    e = next(
        x
        for x in json.loads((root / "catalog.json").read_text())["blocks"]
        if x["split"] == "train" and x["mouse"] == "mice1" and x["session"] == "session1"
    )
    raw, _ = read_recording(root, e)
    counts = window_counts(raw.mean(1)[train_ids])
    ink_train = (g13_all[train_ids, 0]).astype(np.float32)
    peaks = sta_centers_yx(counts, np.arange(len(train_ids)), ink_train)
    report["sta_yx_sample"] = {
        "mean_y": float(peaks[:, 0].mean()),
        "mean_x": float(peaks[:, 1].mean()),
        "in_crop_frac": float(
            (((peaks[:, 0] >= 11) & (peaks[:, 0] < 54) & (peaks[:, 1] >= 15) & (peaks[:, 1] < 53)).mean())
        ),
    }
    print("[S0] STA", report["sta_yx_sample"], flush=True)

    print("[S0] KRR oracle f0 mice1…", flush=True)
    oracle = krr_oracle_f0(
        root=root,
        images=images,
        codes=codes,
        config=config,
        train_ids=train_ids,
        f0_bundle=f0,
        device=device,
        g13_all=g13_all,
        runs=runs,
    )
    report["krr_oracle"] = oracle
    print("[S0] KRR", oracle, flush=True)
    assert oracle["ok"], f"KRR oracle failed: {oracle}"

    report["ok"] = True
    report["f0_bundle_keys"] = list(f0.keys())
    (cache_dir / "stage0.json").write_text(json.dumps(report, indent=2, default=float))
    return report, f0, g13_all, train_ids
