#!/usr/bin/env python3
"""EXP84_v3: audited multi-mouse V1 twin — discovery f0 gate before f4/f5.

ALLOW_KAGGLE_SUBMIT=False. Cache under .cache_tmp/ only. Never edit sources/**.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np
import torch

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths, find_repo_root
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.validation import make_fold_splits
from scripts.exp56_render_transfer import sources
from scripts.exp32_promoted import read_recording
from scripts.exp79_font_raster import render

from siclink.exp84_forward_v1_twin.loss import gain_invariant_poisson_ll_np
from siclink.exp84_forward_v1_twin.v3_data import N_WINDOWS, sta_centers_yx, window_counts
from siclink.exp84_forward_v1_twin.v3_decode import (
    decode_blocks,
    double_center,
    fuse_additive,
    score_choices_rendered,
)
from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery, query_counts_for_bundle
from siclink.exp84_forward_v1_twin.v3_model import JointTwinV3
from siclink.exp84_forward_v1_twin.v3_stage0 import run_stage0
from siclink.exp84_forward_v1_twin.v3_train import (
    empiric_base_rates,
    make_glyph_folds,
    oof_reliability,
    predict_rates_bag,
    train_oof_fold,
)

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp84_forward_v1_twin"
CACHE = REPO / ".cache_tmp" / "exp84_v3"
RUNS = REPO / "runs"
HR = RUNS / "exp79_font_raster" / "high_resolution"
FONT_RUN = RUNS / "exp56_render_transfer"
BETA_GRID = [0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0]


def device_prefer() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_mouse_counts(root, mouse: str) -> list[np.ndarray]:
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    out = []
    for sid in range(1, 5):
        e = next(
            x
            for x in entries
            if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{sid}"
        )
        raw, _ = read_recording(root, e)
        out.append(window_counts(raw.mean(1)))  # (2748, U, W)
    return out


def twin_ll_blocks(models, g13_cand, qcounts, bundle, rel_by_mouse, device):
    L = []
    mice = ("mice1", "mice2")
    for bi in range(len(bundle["msi"])):
        mi, si = int(bundle["msi"][bi, 0]), int(bundle["msi"][bi, 1])
        mouse = mice[mi]
        rates = predict_rates_bag(models, g13_cand, mouse, si, device)
        rel = rel_by_mouse[mouse].numpy()
        L.append(gain_invariant_poisson_ll_np(qcounts[bi], rates, rel))
    return np.stack(L)


def eval_bundle_arms(bundle, L79, L84, betas_by_mouse, label_prefix=""):
    """betas_by_mouse: dict mouse→beta; apply per block."""
    rows = []
    mice = ("mice1", "mice2")
    for name, beta_fn in [
        ("exp79_beta0", lambda mi: 0.0),
        ("exp84_standalone", lambda mi: 1.0),  # decode L84 only via additive huge? use L84 as logits
        ("exp84_fused", lambda mi: betas_by_mouse[mice[mi]]),
    ]:
        if name == "exp84_standalone":
            Lf = np.stack([double_center(L84[b]) for b in range(8)])
        else:
            Lf = np.stack(
                [
                    fuse_additive(L79[b], L84[b], beta_fn(int(bundle["msi"][b, 0])))
                    for b in range(8)
                ]
            )
        ch = decode_blocks(Lf, bundle["util"])
        sc = score_choices_rendered(ch, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]])
        base = score_choices_rendered(
            bundle["choice_exp79"], bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]]
        )
        top1 = float((ch == bundle["truth"]).mean() * 100)
        gate = paired_sample_bootstrap_z(sc.ravel(), base.ravel(), seed=84 + bundle["fold"])
        # glyph clustered delta
        g_delta = np.zeros(340)
        g_n = np.zeros(340)
        for b in range(8):
            for i in range(340):
                t = int(bundle["truth"][b, i])
                g_delta[t] += float(sc[b, i] - base[b, i])
                g_n[t] += 1
        g_delta /= np.maximum(g_n, 1)
        rows.append(
            {
                "task": f"T1_f{bundle['fold']}",
                "arm": name,
                "mean_ocf": float(sc.mean()),
                "delta_vs_exp79": float(sc.mean() - base.mean()),
                "paired_z": float(gate["z"]),
                "top1": top1,
                "ci95_glyph": [float(np.percentile(g_delta, 2.5)), float(np.percentile(g_delta, 97.5))],
            }
        )
    return rows


def select_betas_f0(bundle, L79, L84) -> dict:
    best = {"mice1": 0.0, "mice2": 0.0, "ocf": -1e9}
    # grid search independent per mouse on that mouse's 4 blocks
    for m_i, mouse in enumerate(("mice1", "mice2")):
        best_b, best_ocf = 0.0, -1e9
        blocks = [b for b in range(8) if int(bundle["msi"][b, 0]) == m_i]
        for beta in BETA_GRID:
            ocf_acc = []
            for b in blocks:
                Lf = fuse_additive(L79[b], L84[b], beta)
                ch = decode_blocks(Lf[None], bundle["util"])[0]
                sc = score_choices_rendered(
                    ch, bundle["truth"][b], bundle["rendered"], bundle["pix"][bundle["unseen"]]
                )
                ocf_acc.append(float(sc.mean()))
            mo = float(np.mean(ocf_acc))
            if mo > best_ocf + 1e-9 or (abs(mo - best_ocf) < 1e-9 and beta < best_b):
                best_b, best_ocf = beta, mo
        best[mouse] = best_b
    # joint OCF with selected betas
    rows = eval_bundle_arms(bundle, L79, L84, {"mice1": best["mice1"], "mice2": best["mice2"]})
    fused = next(r for r in rows if r["arm"] == "exp84_fused")
    best["ocf"] = fused["mean_ocf"]
    best["delta"] = fused["delta_vs_exp79"]
    best["rows"] = rows
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not str(CACHE).startswith("/tmp")
    t_all = time.time()
    device = device_prefer()
    report = {
        "experiment": "exp84_v3",
        "ALLOW_KAGGLE_SUBMIT": False,
        "device": str(device),
        "cache": str(CACHE),
    }
    print(f"[v3] device={device} cache={CACHE}", flush=True)

    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(FONT_RUN / "mapping.npz")["code"]
    config = tuple(json.loads((HR / "config.json").read_text())["config"])
    groups = [s.unseen_targets for s in make_fold_splits(images, seed=0)] + sources(images)
    f0_ids, f4_ids, f5_ids = groups[0], groups[4], groups[5]
    exclude = np.unique(np.concatenate([f0_ids, f4_ids, f5_ids]))
    assert len(np.intersect1d(f0_ids, f4_ids)) == 0
    train_pool = np.setdiff1d(np.arange(len(images)), exclude)
    assert len(train_pool) == 2748 - 340 * 3

    # ---- Stage 0 ----
    print("[Stage0] forensic + KRR oracle…", flush=True)
    s0_path = CACHE / "stage0.json"
    skip_s0 = os.environ.get("EXP84_SKIP_STAGE0", "0") == "1" and s0_path.exists()
    if skip_s0:
        s0 = json.loads(s0_path.read_text())
        assert s0.get("ok") and s0.get("krr_oracle", {}).get("ok"), s0
        f0 = load_or_build_gallery(
            0, root=root, runs=RUNS, cache_dir=CACHE, images=images, codes=codes, config=config
        )
        g13_all = np.load(CACHE / "g13_render.npy")
        train_ids = np.setdiff1d(np.arange(len(images)), exclude)
        print("[Stage0] SKIP reuse", s0_path, "KRR", s0["krr_oracle"].get("mice1_top1_mean"), flush=True)
    else:
        s0, f0, g13_all, train_ids = run_stage0(
            root=root,
            runs=RUNS,
            cache_dir=CACHE,
            images=images,
            codes=codes,
            config=config,
            device=device,
            exclude=exclude,
        )
    report["stage0"] = s0
    assert s0["ok"] and s0["krr_oracle"]["ok"]

    eval_only = os.environ.get("EXP84_EVAL_ONLY", "0") == "1"
    force_train = os.environ.get("EXP84_FORCE_TRAIN", "1" if not eval_only else "0") == "1"
    # default: always retrain unless EVAL_ONLY
    ckpt_dir = CACHE / "oof_models"
    ckpt_dir.mkdir(exist_ok=True)

    # ---- Stage 1 ----
    print("[Stage1] 3-fold OOF twin…", flush=True)
    mouse_data = {}
    n_units, n_sess = {}, {"mice1": 4, "mice2": 4}
    for mouse in ("mice1", "mice2"):
        counts_sess = load_mouse_counts(root, mouse)
        n_units[mouse] = counts_sess[0].shape[1]
        base = empiric_base_rates([c[train_ids] for c in counts_sess])
        mouse_data[mouse] = {
            "counts_sess": counts_sess,
            "base": base,
            "rel": torch.ones(n_units[mouse]),
        }

    # STA on fold-train
    peaks = {}
    for mouse in ("mice1", "mice2"):
        c0 = mouse_data[mouse]["counts_sess"][0][train_ids]
        peaks[mouse] = sta_centers_yx(c0, np.arange(len(train_ids)), g13_all[train_ids, 0])

    hold_chunks = make_glyph_folds(train_ids, 3, seed=84)
    models = []
    train_stats = []
    width = 80
    probe = JointTwinV3(n_units, n_sess, n_windows=N_WINDOWS, width=width)
    n_params = probe.n_params()
    report["n_params"] = n_params
    print(f"[Stage1] params={n_params} (target 350k–600k)", flush=True)
    assert 350_000 <= n_params <= 600_000, n_params

    if eval_only and all((ckpt_dir / f"fold{i}.pt").exists() for i in range(3)):
        print("[Stage1] EXP84_EVAL_ONLY load OOF ckpts", flush=True)
        for i in range(3):
            m = JointTwinV3(n_units, n_sess, n_windows=N_WINDOWS, width=width)
            blob = torch.load(ckpt_dir / f"fold{i}.pt", map_location="cpu", weights_only=False)
            m.load_state_dict(blob["state"])
            models.append(m)
        report["train"] = {"skipped": True}
    else:
        assert force_train or not eval_only
        for fi, hold in enumerate(hold_chunks):
            fit_ids = np.setdiff1d(train_ids, hold)
            print(f"[Stage1] fold {fi} fit={len(fit_ids)} hold={len(hold)}", flush=True)
            m = JointTwinV3(n_units, n_sess, n_windows=N_WINDOWS, width=width)
            for mouse in ("mice1", "mice2"):
                m.readouts[mouse].init_sta(peaks[mouse])
                m.init_base_rates(mouse, mouse_data[mouse]["base"])
            stats = train_oof_fold(
                m,
                g13=g13_all,
                mouse_data=mouse_data,
                train_glyph_ids=fit_ids,
                device=device,
                epochs=70 if device.type == "cuda" else 60,
                lr=2e-3,
                seed=84 + fi,
            )
            train_stats.append(stats)
            torch.save({"state": m.state_dict(), "hold": hold}, ckpt_dir / f"fold{fi}.pt")
            models.append(m.cpu())
        report["train"] = train_stats

    print("[Stage1] OOF reliability…", flush=True)
    rel = oof_reliability(models, hold_chunks, g13_all, mouse_data, device)
    for mouse in mouse_data:
        mouse_data[mouse]["rel"] = rel[mouse]
    report["reliability_mean"] = {m: float(rel[m].mean()) for m in rel}

    # ---- Stage 2: f0 gate ----
    print("[Stage2] f0 LL + fusion…", flush=True)
    g13_f0 = g13_all[f0["unseen"]]
    qcounts = query_counts_for_bundle(root, f0, window_counts)
    L84 = twin_ll_blocks(models, g13_f0, qcounts, f0, rel, device)
    L79 = f0["logits"]
    # standalone top1
    stand_top1 = []
    for b in range(8):
        stand_top1.append(float((L84[b].argmax(1) == f0["truth"][b]).mean() * 100))
    stand_top1_mean = float(np.mean(stand_top1))
    corr_ll = float(np.corrcoef(double_center(L84[0]).ravel(), L79[0].ravel())[0, 1])
    report["f0_standalone_top1"] = stand_top1_mean
    report["f0_corr_L84_L79"] = corr_ll
    print(f"[Stage2] f0 stand Top-1={stand_top1_mean:.2f}% corr(L84,L79)={corr_ll:.3f}", flush=True)

    betas = select_betas_f0(f0, L79, L84)
    report["f0_betas"] = {k: betas[k] for k in ("mice1", "mice2", "ocf", "delta")}
    report["f0_rows"] = betas["rows"]
    print("[Stage2] betas", report["f0_betas"], flush=True)

    gate_ok = stand_top1_mean >= 38.0 and float(betas["delta"]) >= 0.20
    report["f0_gate"] = {"pass": gate_ok, "need_top1": 38.0, "need_delta": 0.20}
    print(f"[Stage2] GATE {'PASS' if gate_ok else 'FAIL'}", flush=True)

    if not gate_ok:
        report["verdict"] = "KILL"
        report["note"] = "f0 discovery gate failed — f4/f5 not touched"
        report["wall_s"] = time.time() - t_all
        (OUT / "REPORT_v3.json").write_text(json.dumps(report, indent=2, default=float))
        (CACHE / "REPORT_v3.json").write_text(json.dumps(report, indent=2, default=float))
        print(json.dumps(report["f0_gate"], indent=2), flush=True)
        print("[STOP] discovery fail", flush=True)
        return

    # ---- Stage 3: f4/f5 once ----
    print("[Stage3] f4/f5 confirmation…", flush=True)
    table = list(betas["rows"])
    for fold in (4, 5):
        b = load_or_build_gallery(
            fold, root=root, runs=RUNS, cache_dir=CACHE, images=images, codes=codes, config=config
        )
        # Prefer exp83 cache logits if present for L79
        exp83 = RUNS / "exp83_t1_shortlist" / f"cache_decode_f{fold}.npz"
        if exp83.exists():
            z = np.load(exp83)
            b["logits"] = z["logits"]
            b["truth"] = z["truth"]
            b["choice_exp79"] = z["choice_exp79"]
            b["msi"] = z["mouse_session_index"] if "mouse_session_index" in z.files else z["msi"]
        qc = query_counts_for_bundle(root, b, window_counts)
        L84f = twin_ll_blocks(models, g13_all[b["unseen"]], qc, b, rel, device)
        rows = eval_bundle_arms(
            b, b["logits"], L84f, {"mice1": betas["mice1"], "mice2": betas["mice2"]}
        )
        table.extend(rows)
        print(rows, flush=True)

    f4f = [r for r in table if r["task"] == "T1_f4" and r["arm"] == "exp84_fused"][0]
    f5f = [r for r in table if r["task"] == "T1_f5" and r["arm"] == "exp84_fused"][0]
    conf_ok = (
        f4f["delta_vs_exp79"] >= 0.30
        and f5f["delta_vs_exp79"] >= 0.30
        and f4f["paired_z"] >= 2.5
        and f5f["paired_z"] >= 2.5
    )
    report["table"] = table
    report["confirmation_gate"] = conf_ok
    if conf_ok:
        report["verdict"] = "ITERATE_OR_GO"
        report["note"] = "f4/f5 cleared — T2/T3 not auto-expanded tonight"
    else:
        report["verdict"] = "KILL"
        report["note"] = "f0 passed but f4/f5 failed confirmation"

    report["wall_s"] = time.time() - t_all
    (OUT / "REPORT_v3.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_v3.json").write_text(json.dumps(report, indent=2, default=float))
    print("[done]", report["verdict"], flush=True)


if __name__ == "__main__":
    main()
