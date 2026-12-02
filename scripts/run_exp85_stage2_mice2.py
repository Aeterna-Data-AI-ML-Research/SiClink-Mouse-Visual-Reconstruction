#!/usr/bin/env python3
"""EXP85 Stage 2 — conditional mice2-only early-dense V1 Twin specialist.

Run iff Stage1 Arm_B_opt mice2 f0 Δ < +0.60.
Immutable: REPORT_v4.json, .cache_tmp/exp84_v4/fold{0..4}.pt
ALLOW_KAGGLE_SUBMIT=False. Artifacts → runs/exp85_v4_audit/stage2/
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import numpy as np
import torch

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths, find_repo_root
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.validation import make_fold_splits
from scripts.exp56_render_transfer import sources
from scripts.exp32_promoted import read_recording
from siclink.exp84_forward_v1_twin.v3_decode import (
    decode_blocks,
    double_center,
    fuse_additive,
    score_choices_rendered,
)
from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery
from siclink.exp84_forward_v1_twin.v4_data import N_WINDOWS, build_glyph16, sta_centers_yx_crop
from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np
from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
from siclink.exp84_forward_v1_twin.v4_train import (
    empiric_base_rates,
    make_glyph_folds,
    predict_rates_bag,
    train_fold,
)

assert ALLOW_KAGGLE_SUBMIT is False
assert N_WINDOWS == 7

REPO = find_repo_root()
OUT = REPO / "runs" / "exp85_v4_audit" / "stage2"
CACHE = REPO / ".cache_tmp" / "exp85_stage2"
CACHE_V4 = REPO / ".cache_tmp" / "exp84_v4"
CACHE_S1 = REPO / ".cache_tmp" / "exp85_stage1"
S1_REPORT = REPO / "runs" / "exp85_v4_audit" / "stage1" / "REPORT_stage1.json"
RUNS = REPO / "runs"
V3C = REPO / ".cache_tmp" / "exp84_v3"
V4_REPORT = RUNS / "exp84_forward_v1_twin" / "REPORT_v4.json"

# Exact 10 ms early-dense bins (20–250 ms) — do NOT mutate v4_data.WINDOWS
EARLY_DENSE_WINDOWS = (
    (2, 4),
    (4, 6),
    (6, 8),
    (8, 11),
    (11, 15),
    (15, 20),
    (20, 25),
)
assert len(EARLY_DENSE_WINDOWS) == 7

ALPHA_M2 = [0.0, 0.05, 0.1, 0.15, 0.2, 0.35, 0.5]
BETA_M2 = [0.0, 0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.35]


def window_counts_early(raw: np.ndarray) -> np.ndarray:
    parts = [raw[..., a:b].sum(-1) for a, b in EARLY_DENSE_WINDOWS]
    return np.stack(parts, axis=-1).astype(np.float32)


def device_prefer() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_mice2_counts_early(root) -> list[np.ndarray]:
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    out = []
    for sid in range(1, 5):
        e = next(
            x
            for x in entries
            if x["split"] == "train" and x["mouse"] == "mice2" and x["session"] == f"session{sid}"
        )
        raw, _ = read_recording(root, e)
        # already trial-averaged — do NOT /4
        out.append(window_counts_early(raw.mean(1)))
    return out


def shared_sta_peaks(counts_by_sess: list[np.ndarray], fit_ids: np.ndarray, ink_crop: np.ndarray) -> np.ndarray:
    """Pool all 4 sessions × fit glyphs → one (U,2) peak for shared RF init."""
    pooled = np.concatenate([c[fit_ids] for c in counts_by_sess], 0)  # 4*|fit|, U, W
    gids = np.tile(np.arange(len(fit_ids)), 4)
    return sta_centers_yx_crop(pooled, gids, ink_crop)


def mouse_blocks(bundle, m_i):
    return [b for b in range(8) if int(bundle["msi"][b, 0]) == m_i]


def per_mouse_ocf(bundle, sc):
    out = {}
    for m_i, mouse in enumerate(("mice1", "mice2")):
        blocks = mouse_blocks(bundle, m_i)
        out[mouse] = float(np.mean([sc[b].mean() for b in blocks]))
    out["mean"] = float(sc.mean())
    return out


def score_full(bundle, Lf):
    ch = decode_blocks(Lf, bundle["util"])
    sc = score_choices_rendered(
        ch, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]]
    )
    return ch, sc


def twin_ll_mice2_bag(models, g16, root, bundle, rel_m2, device) -> np.ndarray:
    """LL for all 8 blocks; mice1 zeros (unused). Queries follow truth perm; gallery fixed unseen."""
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    L = []
    for bi in range(len(bundle["msi"])):
        mi, si = int(bundle["msi"][bi, 0]), int(bundle["msi"][bi, 1])
        mouse = ("mice1", "mice2")[mi]
        n = len(bundle["unseen"])
        if mouse != "mice2":
            L.append(np.zeros((n, n), np.float32))
            continue
        e = next(
            x
            for x in entries
            if x["split"] == "train"
            and x["mouse"] == "mice2"
            and x["session"] == f"session{si + 1}"
        )
        raw, _ = read_recording(root, e)
        local = bundle["truth"][bi]
        q_gids = bundle["unseen"][local]
        cand_gids = bundle["unseen"]
        q = window_counts_early(raw[q_gids].mean(1))
        rates = predict_rates_bag(models, g16[cand_gids], "mice2", si, device)
        Li = gain_invariant_poisson_ll_np(q, rates, rel_m2)
        L.append(Li.astype(np.float32))
    return np.stack(L)


def oof_reliability_mice2_early(models, hold_chunks, g16, counts_by_sess, device, power=0.5):
    """rel_power=0.5 from saved early-dense fold holds (mice2 only)."""
    U = counts_by_sess[0].shape[1]
    pred_list, obs_list = [], []
    for fold_i, model in enumerate(models):
        gids = np.asarray(hold_chunks[fold_i], np.int64)
        for si, cg in enumerate(counts_by_sess):
            rates = predict_rates_bag([model], g16[gids], "mice2", si, device)
            pred_list.append(rates.mean(-1))
            obs_list.append(cg[gids].mean(-1))
    P = np.concatenate(pred_list, 0)
    O = np.concatenate(obs_list, 0)
    r = np.zeros(U, np.float64)
    for u in range(U):
        if P[:, u].std() < 1e-8 or O[:, u].std() < 1e-8:
            continue
        r[u] = np.corrcoef(P[:, u], O[:, u])[0, 1]
    r = np.nan_to_num(np.maximum(r, 0.0), nan=0.0) ** power
    if r.mean() < 1e-8:
        r = np.ones(U)
    else:
        r = r / r.mean()
    return np.clip(r, 0.05, 10.0).astype(np.float32)


def std_match_block(X: np.ndarray, L79b: np.ndarray) -> np.ndarray:
    """Global per-block scalar std match (NEVER row-wise)."""
    return (X.astype(np.float64) * (float(np.std(L79b)) / (float(np.std(X)) + 1e-6))).astype(np.float32)


def scale_L84_global(L84_raw: np.ndarray, L79: np.ndarray, blocks) -> tuple[np.ndarray, float]:
    l79_std = float(np.mean([double_center(L79[b]).std() for b in blocks]))
    l84_std = float(np.mean([double_center(L84_raw[b]).std() for b in blocks]))
    scale = l79_std / max(l84_std, 1e-6)
    out = L84_raw.astype(np.float64) * scale
    return out.astype(np.float32), scale


def fuse_hybrid(L79, L84_m1, L84_m2, msi, beta_m1, alpha_m2=None, beta_m2=None, mode="beta"):
    """mice1: L79 + β1 * L84_m1; mice2: either β2*fuse or α-mix."""
    out = []
    for b in range(len(L79)):
        mi = int(msi[b, 0])
        if mi == 0:
            out.append(fuse_additive(L79[b], L84_m1[b], beta_m1))
        else:
            if mode == "alpha":
                a = float(alpha_m2)
                mix = (1.0 - a) * L79[b].astype(np.float64) + a * L84_m2[b].astype(np.float64)
                out.append(mix.astype(np.float32))
            else:
                out.append(fuse_additive(L79[b], L84_m2[b], float(beta_m2)))
    return np.stack(out)


def fuse_mice2_only(Lf_mice1_frozen, L79, L84_m2, msi, *, mode, beta=0.0, alpha=0.0):
    """Keep mice1 blocks exactly; replace mice2 with β or α-iso fusion."""
    out = []
    for b in range(len(L79)):
        if int(msi[b, 0]) == 0:
            out.append(Lf_mice1_frozen[b].astype(np.float32))
        else:
            if mode == "alpha":
                mix = (1.0 - alpha) * L79[b].astype(np.float64) + alpha * L84_m2[b].astype(np.float64)
                out.append(std_match_block(mix.astype(np.float32), L79[b]))
            else:
                out.append(fuse_additive(L79[b], L84_m2[b], float(beta)))
    return np.stack(out)


def tune_mice2_f0(bundle, Lf_m1, L79, L84_m2):
    """Tune mice2 only on f0; mice1 frozen to Stage1 winning fused logits."""
    blocks = mouse_blocks(bundle, 1)
    best = {"mode": "beta", "beta": 0.0, "alpha": 0.0, "ocf_mice2": -1e9}
    for b2 in BETA_M2:
        Lf = fuse_mice2_only(Lf_m1, L79, L84_m2, bundle["msi"], mode="beta", beta=b2)
        sc = score_full(bundle, Lf)[1]
        mo = float(np.mean([sc[b].mean() for b in blocks]))
        print(f"  [s2 tune] β2={b2:.2f} mice2_ocf={mo:.3f}", flush=True)
        if mo > best["ocf_mice2"] + 1e-9:
            best = {"mode": "beta", "beta": b2, "alpha": 0.0, "ocf_mice2": mo}
    for a in ALPHA_M2:
        Lf = fuse_mice2_only(Lf_m1, L79, L84_m2, bundle["msi"], mode="alpha", alpha=a)
        sc = score_full(bundle, Lf)[1]
        mo = float(np.mean([sc[b].mean() for b in blocks]))
        print(f"  [s2 tune] α2={a:.2f} mice2_ocf={mo:.3f}", flush=True)
        if mo > best["ocf_mice2"] + 1e-9:
            best = {"mode": "alpha", "beta": 0.0, "alpha": a, "ocf_mice2": mo}
    return best


def rebuild_stage1_winning_Lf(bundle, L79, L84_raw, selects, win_arm):
    """Exact Stage1 fusion for winning arm (global scale, same recipes)."""
    from scripts.run_exp85_stage1_audit import fuse_iso, fuse_opt, fuse_v4, scale_L84_global as s1_scale

    L84s, scale = s1_scale(L84_raw, L79)
    if win_arm == "v4_exact":
        betas = selects["v4_betas"]
        Lf = fuse_v4(L79, L84s, bundle["msi"], betas)
    elif win_arm == "Arm_B_opt":
        alphas = {m: selects["opt"][m]["alpha"] for m in ("mice1", "mice2")}
        gammas = {m: selects["opt"][m]["gamma"] for m in ("mice1", "mice2")}
        Lf = fuse_opt(L79, L84s, bundle["msi"], alphas, gammas)
    elif win_arm == "Arm_B_iso":
        alphas = {m: selects["iso"][m]["alpha"] for m in ("mice1", "mice2")}
        Lf = fuse_iso(L79, L84s, bundle["msi"], alphas)
    else:
        raise ValueError(win_arm)
    return Lf.astype(np.float32), float(scale)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not str(CACHE).startswith("/tmp")
    t0 = time.time()
    report = {
        "experiment": "exp85_stage2_v5_mice2_FIX",
        "ALLOW_KAGGLE_SUBMIT": False,
        "early_dense_windows": [list(w) for w in EARLY_DENSE_WINDOWS],
        "rel_power": 0.5,
    }

    if not S1_REPORT.exists():
        report["verdict"] = "BLOCKED"
        report["note"] = f"Stage1 report missing: {S1_REPORT}"
        (OUT / "REPORT_stage2.json").write_text(json.dumps(report, indent=2))
        print("[exp85/s2] BLOCKED — Stage1 not done", flush=True)
        return

    s1 = json.loads(S1_REPORT.read_text())
    trigger = s1.get("stage2_trigger") or {}
    report["stage1_trigger"] = trigger
    # EXP85_v2_FIX: always re-score Stage2 alignment (trigger logged; do not SKIP)
    force_fix = os.environ.get("EXP85_FORCE_STAGE2", "1") == "1"
    if not trigger.get("run_stage2", False) and not force_fix:
        report["verdict"] = "SKIP"
        report["note"] = (
            f"Arm_B_opt mice2 f0 Δ={trigger.get('Arm_B_opt_mice2_f0_delta')} >= +0.60; Stage2 not required"
        )
        (OUT / "REPORT_stage2.json").write_text(json.dumps(report, indent=2, default=float))
        (OUT / "REPORT_stage2.md").write_text(
            f"# EXP85 Stage 2 — SKIP\n\n{report['note']}\n"
        )
        print("[exp85/s2] SKIP", report["note"], flush=True)
        return

    device = device_prefer()
    report["device"] = str(device)
    print(f"[exp85/s2] start device={device} force_fix={force_fix}", flush=True)

    s1_table = s1.get("table") or []
    f0_rows = [r for r in s1_table if r.get("task") == "T1_f0"]
    by = {r["arm"]: r for r in f0_rows}
    cand_arms = [a for a in ("v4_exact", "Arm_B_opt", "Arm_B_iso") if a in by]
    win_arm = max(cand_arms, key=lambda a: by[a]["mean_ocf"])
    # Stage1 best mice2 among arms that used rel_power=0.5 twin
    twin_arms = [a for a in ("v4_exact", "Arm_B_opt", "Arm_B_iso") if a in by]
    s1_best_m2_arm = max(twin_arms, key=lambda a: by[a]["mice2_ocf"])
    s1_best_m2 = float(by[s1_best_m2_arm]["mice2_ocf"])
    s1_win_m1 = float(by[win_arm]["mice1_ocf"])
    selects = s1.get("selects") or {}
    report["mice1_frozen_arm"] = win_arm
    report["stage1_best_mice2"] = {
        "arm": s1_best_m2_arm,
        "ocf": s1_best_m2,
        "Arm_B_opt_delta_mice2": by.get("Arm_B_opt", {}).get("delta_mice2"),
    }
    print(
        f"[exp85/s2] freeze mice1 via {win_arm} (s1_m1={s1_win_m1:.3f}); "
        f"S1 best mice2={s1_best_m2:.3f} ({s1_best_m2_arm})",
        flush=True,
    )

    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(RUNS / "exp56_render_transfer" / "mapping.npz")["code"]
    config = tuple(
        json.loads((RUNS / "exp79_font_raster" / "high_resolution" / "config.json").read_text())["config"]
    )
    groups = [s.unseen_targets for s in make_fold_splits(images, seed=0)] + sources(images)
    f0_ids, f4_ids, f5_ids = map(np.asarray, (groups[0], groups[4], groups[5]))
    train_ids = np.setdiff1d(np.arange(len(images)), np.unique(np.concatenate([f0_ids, f4_ids, f5_ids])))
    assert len(train_ids) == 1728, len(train_ids)

    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    n_units, n_sess = {}, {"mice1": 4, "mice2": 4}
    for mouse in ("mice1", "mice2"):
        e = next(
            x
            for x in entries
            if x["split"] == "train" and x["mouse"] == mouse and x["session"] == "session1"
        )
        raw, _ = read_recording(root, e)
        n_units[mouse] = int(raw.shape[2])
    assert n_units["mice2"] == 78

    counts_m2 = load_mice2_counts_early(root)
    g16 = np.load(CACHE_V4 / "g16_render.npy")
    assert g16.shape[1:] == (16, 48, 48)

    models = []
    hold_chunks = []
    train_stats = []
    for fi in range(5):
        out_p = CACHE / f"fold{fi}_mice2_early.pt"
        assert out_p.exists(), f"ZERO retraining: missing {out_p}"
        print(f"[exp85/s2] fold{fi} cache hit (no retrain)", flush=True)
        blob = torch.load(out_p, map_location="cpu", weights_only=False)
        m = JointTwinV4(n_units, n_sess, n_windows=7, width=48)
        m.load_state_dict(blob["state"])
        m.eval()
        hold = np.asarray(blob["hold"], np.int64)
        hold_chunks.append(hold)
        train_stats.append(blob.get("stats", {"cached": True}))
        models.append(m)
    report["train"] = train_stats
    report["zero_retrain"] = True

    # OOF rel_power=0.5 from saved early-dense holds
    print("[exp85/s2] OOF reliability mice2 rel_power=0.5…", flush=True)
    rel_m2 = oof_reliability_mice2_early(
        models, hold_chunks, g16, counts_m2, torch.device("cpu"), power=0.5
    )
    assert not np.allclose(rel_m2, 1.0), "rel_m2 must not be uniform ones"
    report["reliability_mice2"] = {
        "power": 0.5,
        "min": float(rel_m2.min()),
        "med": float(np.median(rel_m2)),
        "max": float(rel_m2.max()),
        "mean": float(rel_m2.mean()),
    }
    print(f"[exp85/s2] rel_m2 {report['reliability_mice2']}", flush=True)

    # ---- f0 eval ----
    f0 = load_or_build_gallery(
        0, root=root, runs=RUNS, cache_dir=V3C, images=images, codes=codes, config=config
    )
    L79 = f0["logits"].astype(np.float32)
    L84_s1_path = CACHE_S1 / "L84_f0_cpu.npy"
    assert L84_s1_path.exists(), L84_s1_path
    L84_s1 = np.load(L84_s1_path)

    # Exact Stage1 winning fused logits → freeze mice1 blocks
    Lf_s1_win, scale_s1 = rebuild_stage1_winning_Lf(f0, L79, L84_s1, selects, win_arm)
    ch_s1, sc_s1 = score_full(f0, Lf_s1_win)
    pm_s1 = per_mouse_ocf(f0, sc_s1)
    assert abs(pm_s1["mice1"] - s1_win_m1) < 1e-4, (
        f"rebuild mice1 OCF {pm_s1['mice1']} != stage1 {s1_win_m1}"
    )

    print("[exp85/s2] mice2 early-dense LL f0 (aligned q_gids)…", flush=True)
    L84_m2_path = CACHE / "L84_f0_mice2_early.npy"
    if L84_m2_path.exists():
        L84_m2_raw = np.load(L84_m2_path)
        print("[exp85/s2] L84_m2 cache hit", flush=True)
    else:
        L84_m2_raw = twin_ll_mice2_bag(models, g16, root, f0, rel_m2, device)
        np.save(L84_m2_path, L84_m2_raw)
    L84_m2, scale_m2 = scale_L84_global(L84_m2_raw, L79, mouse_blocks(f0, 1))
    report["scales"] = {"stage1_global": scale_s1, "mice2_early": scale_m2}

    # Anti-scramble hard asserts (BEFORE tuning)
    # Pearson must be on double-centered logits (raw LL vs L79 is near-zero by construction).
    m2_blocks = mouse_blocks(f0, 1)
    top1s = []
    for b in m2_blocks:
        top1s.append(float((L84_m2_raw[b].argmax(-1) == f0["truth"][b]).mean() * 100.0))
    standalone_top1_m2 = float(np.mean(top1s))
    L84_dc_flat = np.concatenate([double_center(L84_m2[b]).ravel() for b in m2_blocks]).astype(np.float64)
    L79_dc_flat = np.concatenate([double_center(L79[b]).ravel() for b in m2_blocks]).astype(np.float64)
    corr_m2 = float(np.corrcoef(L84_dc_flat, L79_dc_flat)[0, 1])
    corr_raw = float(
        np.corrcoef(
            np.concatenate([L84_m2[b].ravel() for b in m2_blocks]).astype(np.float64),
            np.concatenate([L79[b].ravel() for b in m2_blocks]).astype(np.float64),
        )[0, 1]
    )
    report["anti_scramble"] = {
        "standalone_argmax_top1_m2": standalone_top1_m2,
        "corr_L84m2_L79m2_double_center": corr_m2,
        "corr_L84m2_L79m2_raw_uncentered": corr_raw,
        "corr_L84m2_L79m2": corr_m2,
        "per_block_top1": top1s,
    }
    print(
        f"[exp85/s2] ANTI-SCRAMBLE standalone_top1_m2={standalone_top1_m2:.2f}% "
        f"corr_DC(L84,L79)={corr_m2:.4f} (raw_uncentered={corr_raw:.4f})",
        flush=True,
    )
    assert standalone_top1_m2 >= 10.0, f"standalone_top1_m2={standalone_top1_m2} < 10 (scrambled?)"
    assert corr_m2 >= 0.50, f"corr_L84m2_L79m2_DC={corr_m2} < 0.50 (misaligned?)"

    print("[exp85/s2] tune mice2 on f0 (mice1 frozen)…", flush=True)
    sel = tune_mice2_f0(f0, Lf_s1_win, L79, L84_m2)
    report["select_mice2"] = sel
    Lf = fuse_mice2_only(
        Lf_s1_win, L79, L84_m2, f0["msi"], mode=sel["mode"], beta=sel["beta"], alpha=sel["alpha"]
    )
    ch, sc = score_full(f0, Lf)
    sc79 = score_choices_rendered(
        f0["choice_exp79"], f0["truth"], f0["rendered"], f0["pix"][f0["unseen"]]
    )
    pm = per_mouse_ocf(f0, sc)
    pm79 = per_mouse_ocf(f0, sc79)
    m1_err = abs(pm["mice1"] - s1_win_m1)
    assert m1_err < 1e-4, f"|s2_m1 - s1_m1|={m1_err} (mice1 must stay frozen)"
    gate = paired_sample_bootstrap_z(
        sc.reshape(-1, sc.shape[-1]).mean(0),
        sc79.reshape(-1, sc79.shape[-1]).mean(0),
        seed=852,
    )
    f0_row = {
        "task": "T1_f0",
        "arm": "v5_mice2_hybrid",
        "mean_ocf": pm["mean"],
        "mice1_ocf": pm["mice1"],
        "mice2_ocf": pm["mice2"],
        "delta_mean": pm["mean"] - pm79["mean"],
        "delta_mice2_vs_exp79": pm["mice2"] - pm79["mice2"],
        "delta_mice2_vs_stage1_best": pm["mice2"] - s1_best_m2,
        "paired_z_glyph_vs_exp79": float(gate["z"]),
        "top1_bayes": float((ch == f0["truth"]).mean() * 100),
        "abs_mice1_vs_stage1": m1_err,
    }
    report["f0"] = f0_row
    print(
        f"[exp85/s2] f0 OCF={pm['mean']:.3f} m1={pm['mice1']:.3f} m2={pm['mice2']:.3f} "
        f"Δm2_vs_S1={f0_row['delta_mice2_vs_stage1_best']:+.3f} |m1-s1|={m1_err:.2e}",
        flush=True,
    )

    gate_ok = f0_row["delta_mice2_vs_stage1_best"] >= 0.30
    report["f0_gate"] = {
        "pass": gate_ok,
        "need": "mice2 f0 OCF >= Stage1 best mice2 (rel_power=0.5) + 0.30",
        "delta": f0_row["delta_mice2_vs_stage1_best"],
    }

    table = [f0_row]
    if gate_ok:
        for fold in (4, 5):
            print(f"[exp85/s2] confirm f{fold}…", flush=True)
            b = load_or_build_gallery(
                fold, root=root, runs=RUNS, cache_dir=V3C, images=images, codes=codes, config=config
            )
            exp83 = RUNS / "exp83_t1_shortlist" / f"cache_decode_f{fold}.npz"
            if exp83.exists():
                z = np.load(exp83)
                b["logits"] = z["logits"]
                b["truth"] = z["truth"]
                b["choice_exp79"] = z["choice_exp79"]
                b["msi"] = z["mouse_session_index"] if "mouse_session_index" in z.files else z["msi"]
            L79f = b["logits"].astype(np.float32)
            L84f_m1_path = CACHE_S1 / f"L84_f{fold}_cpu.npy"
            assert L84f_m1_path.exists(), L84f_m1_path
            L84f_s1 = np.load(L84f_m1_path)
            Lf_win_f, _ = rebuild_stage1_winning_Lf(b, L79f, L84f_s1, selects, win_arm)
            L84f_m2_raw = twin_ll_mice2_bag(models, g16, root, b, rel_m2, device)
            L84f_m2, _ = scale_L84_global(L84f_m2_raw, L79f, mouse_blocks(b, 1))
            Lff = fuse_mice2_only(
                Lf_win_f, L79f, L84f_m2, b["msi"], mode=sel["mode"], beta=sel["beta"], alpha=sel["alpha"]
            )
            chf, scf = score_full(b, Lff)
            scb = score_choices_rendered(
                b["choice_exp79"], b["truth"], b["rendered"], b["pix"][b["unseen"]]
            )
            pmf = per_mouse_ocf(b, scf)
            pmb = per_mouse_ocf(b, scb)
            zg = paired_sample_bootstrap_z(
                scf.reshape(-1, scf.shape[-1]).mean(0),
                scb.reshape(-1, scb.shape[-1]).mean(0),
                seed=852 + fold,
            )
            row = {
                "task": f"T1_f{fold}",
                "arm": "v5_mice2_hybrid",
                "mean_ocf": pmf["mean"],
                "mice1_ocf": pmf["mice1"],
                "mice2_ocf": pmf["mice2"],
                "delta_mean": pmf["mean"] - pmb["mean"],
                "delta_mice2_vs_exp79": pmf["mice2"] - pmb["mice2"],
                "paired_z_glyph": float(zg["z"]),
            }
            table.append(row)
            print(
                f"  f{fold} OCF={row['mean_ocf']:.3f} m2={row['mice2_ocf']:.3f} "
                f"Δ={row['delta_mean']:+.3f} z={row['paired_z_glyph']:.2f}",
                flush=True,
            )
        report["verdict"] = "KEEP"
    else:
        report["verdict"] = "KILL" if f0_row["delta_mice2_vs_stage1_best"] < 0.05 else "KILL"
        report["note"] = "f0 mice2 gate failed — no f4/f5 touch"

    report["table"] = table
    report["wall_s"] = time.time() - t0
    (OUT / "REPORT_stage2.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_stage2.json").write_text(json.dumps(report, indent=2, default=float))
    lines = [
        "# EXP85 Stage 2 — v5_mice2 FIX",
        "",
        f"**Verdict: {report['verdict']}** · wall={report['wall_s']:.0f}s",
        "",
        f"- Trigger: `{trigger}`",
        f"- Anti-scramble: `{report['anti_scramble']}`",
        f"- f0 gate: `{report['f0_gate']}`",
        f"- select: `{sel}`",
        "",
        "| Task | m1 | m2 | mean | Δm2 vs S1/exp79 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in table:
        d = r.get("delta_mice2_vs_stage1_best", r.get("delta_mice2_vs_exp79", float("nan")))
        lines.append(
            f"| {r['task']} | {r['mice1_ocf']:.3f} | {r['mice2_ocf']:.3f} | {r['mean_ocf']:.3f} | {d:+.3f} |"
        )
    (OUT / "REPORT_stage2.md").write_text("\n".join(lines))
    print("[exp85/s2] DONE", report["verdict"], flush=True)


if __name__ == "__main__":
    main()
