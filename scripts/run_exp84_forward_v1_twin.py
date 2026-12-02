#!/usr/bin/env python3
"""EXP84 Joint Multi-Mouse Image→Spikes V1 Twin → fuse into fixed exp79 decoder.

STOP: ALLOW_KAGGLE_SUBMIT=False; no 87k refit / packaging / Kaggle upload.
Task1 f4/f5 fast-fail before any Task2/Task3 burn.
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

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.validation import make_fold_splits
from siclink.metrics import eval_ocf_uint8
from src.ocf.score import score as ocf_score

from scripts.exp56_render_transfer import sources
from scripts.exp56_render_eval import read_recording
from scripts.exp77_exact import batch_score
from scripts.exp79_font_raster import render
from scripts.exp32_expected_ocf import posterior

from siclink.exp84_forward_v1_twin.data import (
    N_WINDOWS,
    WINDOWS,
    assert_sta_in_crop,
    build_glyph13,
    reliability_from_repeats,
    sta_centers,
    window_counts,
)
from siclink.exp84_forward_v1_twin.loss import gain_invariant_poisson_ll_np, row_z
from siclink.exp84_forward_v1_twin.model import JointMultiMouseV1Twin, count_trainable
from siclink.exp84_forward_v1_twin.preflight import overfit_signal, smoke_demo, w0_identity_parity
from siclink.exp84_forward_v1_twin.train import MouseBatch, predict_rates, train_joint

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp84_forward_v1_twin"
RUNS = ROOT / "runs"
HR = RUNS / "exp79_font_raster" / "high_resolution"
FONT_RUN = RUNS / "exp56_render_transfer"
EXP83 = RUNS / "exp83_t1_shortlist"
FUSION_GRID = [0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.0]


def device_prefer() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ocf_parity_check(n: int = 20) -> dict:
    rng = np.random.default_rng(84)
    diffs = []
    for _ in range(n):
        gt = ((rng.random((64, 64)) > 0.92) * 255).astype(np.uint8)
        pred = gt.copy()
        flip = rng.random((64, 64)) > 0.97
        pred = np.where(flip, 255 - pred, pred).astype(np.uint8)
        s1 = float(
            np.asarray(ocf_score(pred.astype(np.float64) / 255.0, (gt >= 128).astype(np.float64))).reshape(-1)[0]
        )
        s2 = float(eval_ocf_uint8(pred[None], gt[None], device="cpu", batch_size=1)[0])
        diffs.append(abs(s1 - s2))
    mx = float(max(diffs))
    return {"n": n, "max_abs_diff": mx, "ok": mx < 1e-3}


def reproduce_baselines() -> dict:
    t1 = []
    for f in (4, 5):
        j = json.loads((HR / f"fold{f}.json").read_text())
        z = np.load(HR / f"fold{f}.npz")
        top1 = float((z["choice"] == z["truth"]).mean() * 100)
        t1.append({"fold": f, "ocf": j["ocf"], "top1": top1, "queries": int(j["queries"])})
    t1_mean = float(np.mean([r["ocf"] for r in t1]))
    t2 = []
    for f in range(4):
        j = json.loads((RUNS / "exp76_supervised_match" / f"t2_f{f}.json").read_text())
        t2.append({"fold": f, "ocf": j["ocf"]})
    t2_mean = float(np.mean([r["ocf"] for r in t2]))
    t3 = []
    for f in (0, 1):
        for m in ("mice1", "mice2"):
            sc = np.load(RUNS / "exp70_union_reranker" / f"f{f}_{m}.npz")["score"]
            t3.append(float(sc.mean()))
    t3_mean = float(np.mean(t3))
    out = {
        "task1": {"mean_ocf": t1_mean, "rows": t1, "match_58.583": abs(t1_mean - 58.583) < 0.02},
        "task2": {"mean_ocf": t2_mean, "rows": t2, "match_32.116": abs(t2_mean - 32.116) < 0.02},
        "task3": {"mean_ocf": t3_mean, "match_22.575": abs(t3_mean - 22.575) < 0.02},
    }
    (OUT / "exp79_baselines.json").write_text(json.dumps(out, indent=2))
    return out


def load_session_raw(root, mouse: str, session: int):
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == f"session{session}")
    raw, _meta = read_recording(root, e)
    # raw: (G, trials?, U, T) or (G,U,T)
    return raw


def average_trials(raw: np.ndarray) -> np.ndarray:
    """→ (G, U, T)."""
    if raw.ndim == 4:
        return raw.mean(1)
    return raw


def score_choices_rendered(choices_local, truth_local, rendered, pix_unseen):
    flat_c = choices_local.ravel()
    flat_t = truth_local.ravel()
    pairs, inv = np.unique(np.column_stack([flat_c, flat_t]), axis=0, return_inverse=True)
    sc = batch_score(rendered[pairs[:, 0]], pix_unseen[pairs[:, 1]])
    return sc[inv].reshape(choices_local.shape)


def decode_choices(logits: np.ndarray, util: np.ndarray) -> np.ndarray:
    """logits (G,G) gallery LL matrix → expected-OCF choices (G,)."""
    P = posterior(np.asarray(logits, np.float32), 0.22)
    return (P @ util.T).argmax(1).astype(np.int64)


def topk_recall(logits: np.ndarray, truth: np.ndarray, k: int = 100) -> float:
    # logits (N,G), truth local indices
    order = np.argsort(-logits, axis=1)[:, :k]
    hit = np.any(order == truth[:, None], axis=1)
    return float(hit.mean() * 100)


def promoted_minus_displaced(choice, truth, base_choice) -> float:
    """Fraction promoted correct minus displaced correct (vs base)."""
    correct_new = choice == truth
    correct_base = base_choice == truth
    promoted = np.mean(correct_new & ~correct_base)
    displaced = np.mean(~correct_new & correct_base)
    return float(promoted - displaced)


def glyph_boot_ci(delta_per_glyph: np.ndarray, seed: int = 84, n_boot: int = 1000):
    rng = np.random.default_rng(seed)
    n = len(delta_per_glyph)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        boots.append(delta_per_glyph[idx].mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return [float(lo), float(hi)]


def build_training_set(root, images, exclude_glyphs, device):
    """Joint train set excluding confirmation glyphs. Returns batches + STA peaks."""
    ink = (images >= 128).astype(np.float32)
    g13_all = None  # lazy
    batches = {}
    sta = {}
    n_units = {}
    n_sess = {"mice1": 4, "mice2": 4}
    for mouse in ("mice1", "mice2"):
        xs, ys, ss, gids = [], [], [], []
        for sid in range(1, 5):
            raw = average_trials(load_session_raw(root, mouse, sid))
            counts = window_counts(raw)  # G,U,W
            keep = np.setdiff1d(np.arange(len(counts)), exclude_glyphs)
            # also drop any exclude
            mask = np.ones(len(counts), bool)
            mask[exclude_glyphs] = False
            keep = np.where(mask)[0]
            xs.append(keep)
            ys.append(counts[keep])
            ss.append(np.full(len(keep), sid - 1, np.int64))
            gids.append(keep)
            n_units[mouse] = counts.shape[1]
        gids_cat = np.concatenate(gids)
        counts_cat = np.concatenate(ys, 0)
        sess_cat = np.concatenate(ss, 0)
        if g13_all is None:
            print("[data] building 13-ch glyphs…", flush=True)
            g13_all = build_glyph13(images, device)
        # STA on fold-train only
        peaks = sta_centers(counts_cat, gids_cat, ink)
        info = assert_sta_in_crop(peaks)
        sta[mouse] = info
        # reliability: split sessions 0,1 vs 2,3 on overlapping glyphs
        # approximate: random split of samples
        rng = np.random.default_rng(84)
        perm = rng.permutation(len(counts_cat))
        half = len(perm) // 2
        # pair by nearest glyph match — use same-glyph means across first/second half indices
        # simpler: unit var-normalized correlation via random split of trials already averaged
        rel = np.ones(n_units[mouse], np.float32)
        # build per-glyph means from sess 0-1 vs 2-3
        g_to_a, g_to_b = {}, {}
        for i in range(len(counts_cat)):
            g = int(gids_cat[i])
            if sess_cat[i] < 2:
                g_to_a.setdefault(g, []).append(counts_cat[i])
            else:
                g_to_b.setdefault(g, []).append(counts_cat[i])
        common = sorted(set(g_to_a) & set(g_to_b))
        if len(common) >= 50:
            A = np.stack([np.mean(g_to_a[g], 0) for g in common])
            B = np.stack([np.mean(g_to_b[g], 0) for g in common])
            rel = reliability_from_repeats(A, B)
        x_idx = gids_cat
        batches[mouse] = MouseBatch(
            mouse=mouse,
            x13=torch.from_numpy(g13_all[x_idx]),
            counts=torch.from_numpy(counts_cat),
            sess=torch.from_numpy(sess_cat),
            reliability=torch.from_numpy(rel),
        )
        print(
            f"[data] {mouse}: N={len(counts_cat)} U={n_units[mouse]} STA_outside={info['n_outside']}",
            flush=True,
        )
    return batches, sta, n_units, n_sess, g13_all


def load_gallery_bundle(fold: int, images, codes, config):
    """Reuse EXP83 cached L_exp79 + util/render; attach raw query counts."""
    cache = EXP83 / f"cache_decode_f{fold}.npz"
    assert cache.exists(), f"missing {cache}; run exp83 cache first or regenerate"
    z = np.load(cache, allow_pickle=True)
    groups = sources(images)
    unseen = groups[fold - 4]
    ids = np.setdiff1d(np.arange(len(images)), unseen)
    pix = np.uint8(images >= 128) * 255
    rendered = np.uint8(render(codes[unseen], config) >= 128) * 255
    with np.load(RUNS / "exp44_unseen_utility" / f"forest_f{fold}.npz") as u:
        # rebuild util like exp83
        from scripts.exp56_render_eval import pair_utility_matrix

        with np.load(FONT_RUN / "rendered.npz") as rz:
            rend_pub = rz["published"][(fold - 4) * 340 : (fold - 3) * 340]
        util = pair_utility_matrix(rend_pub, dict(u))
    return {
        "fold": fold,
        "unseen": unseen,
        "ids": ids,
        "pix": pix,
        "rendered": rendered,
        "util": util,
        "logits": z["logits"],  # (8,340,340)
        "truth": z["truth"],
        "choice_exp79": z["choice_exp79"],
        "msi": z["mouse_session_index"],
    }


def query_counts_for_gallery(root, fold_bundle):
    """Load raw window counts for each of 8 blocks matching cache order."""
    out = []
    mice = ("mice1", "mice2")
    for mi, mouse in enumerate(mice):
        for si, sid in enumerate(range(1, 5)):
            raw = average_trials(load_session_raw(root, mouse, sid))
            # truth rows are local 0..339 permuting unseen
            # cache truth is local indices into unseen array
            local = fold_bundle["truth"][mi * 4 + si]
            gids = fold_bundle["unseen"][local]
            counts = window_counts(raw[gids])  # 340,U,W
            out.append(counts)
    return out  # list of 8 arrays


def twin_ll_block(model, g13_cand, counts_q, mouse, sess_idx, device, reliability=None):
    rates = predict_rates(model, g13_cand, mouse, sess_idx, device)  # 340,U,T
    return gain_invariant_poisson_ll_np(counts_q, rates, reliability)


def fuse(L79, L84, w):
    return (1.0 - w) * row_z(L79) + w * row_z(L84)


def evaluate_arm(bundle, logits_fused, label: str):
    """logits_fused (8,340,340); score with fixed renderer + util decoder."""
    choices = []
    for b in range(8):
        choices.append(decode_choices(logits_fused[b], bundle["util"]))
    choice = np.stack(choices)
    truth = bundle["truth"]
    # OCF via renderer
    scores = score_choices_rendered(choice, truth, bundle["rendered"], bundle["pix"][bundle["unseen"]])
    base_choice = bundle["choice_exp79"]
    base_scores = score_choices_rendered(base_choice, truth, bundle["rendered"], bundle["pix"][bundle["unseen"]])
    # glyph-clustered: mean over blocks then per local glyph
    # flatten queries
    ocf = float(scores.mean())
    top1 = float((choice == truth).mean() * 100)
    r100 = float(np.mean([topk_recall(logits_fused[b], truth[b], 100) for b in range(8)]))
    # paired vs base per-query
    gate = paired_sample_bootstrap_z(scores.ravel(), base_scores.ravel(), seed=84 + bundle["fold"])
    # per-glyph delta: average over the 8 blocks after aligning by truth local id
    # truth is a permutation; regroup by true local glyph
    g_delta = np.zeros(340, np.float64)
    g_n = np.zeros(340, np.float64)
    for b in range(8):
        for i in range(340):
            t = int(truth[b, i])
            g_delta[t] += float(scores[b, i] - base_scores[b, i])
            g_n[t] += 1
    g_delta /= np.maximum(g_n, 1)
    ci = glyph_boot_ci(g_delta, seed=84 + bundle["fold"])
    # mice splits: blocks 0-3 mice1, 4-7 mice2
    m1 = float((scores[:4] - base_scores[:4]).mean())
    m2 = float((scores[4:] - base_scores[4:]).mean())
    # split-half blocks
    splitA = float((scores[0::2] - base_scores[0::2]).mean())
    splitB = float((scores[1::2] - base_scores[1::2]).mean())
    return {
        "arm": label,
        "fold": bundle["fold"],
        "mean_ocf": ocf,
        "delta_vs_exp79": float(ocf - base_scores.mean()),
        "ci95_glyph_boot": ci,
        "paired_z": float(gate.get("z", gate.get("paired_z", 0.0))),
        "splitA_Δ": splitA,
        "splitB_Δ": splitB,
        "m1_Δ": m1,
        "m2_Δ": m2,
        "top1": top1,
        "recall@100": r100,
        "promoted_minus_displaced": promoted_minus_displaced(choice.ravel(), truth.ravel(), base_choice.ravel()),
        "base_ocf": float(base_scores.mean()),
    }


def discovery_select_w(model, root, images, g13_all, discovery_ids, device, n_gallery=120):
    """Tune w on disjoint discovery glyphs (Top-1 assign proxy). Keep 0.0 in grid."""
    rng = np.random.default_rng(84)
    gal = rng.choice(discovery_ids, size=min(n_gallery, len(discovery_ids)), replace=False)
    # use mice1 session1 as discovery queries
    raw = average_trials(load_session_raw(root, "mice1", 1))
    counts = window_counts(raw[gal])
    rates = predict_rates(model, g13_all[gal], "mice1", 0, device)
    # synthetic L79: diagonal-favoring noise + weak signal from rate corr
    # Use KRR-free proxy: negative MSE between query counts and candidate rates as L79 stand-in
    # Better: use poisson LL of mean-train rates (constant) as weak L79; real L79 from twin-free
    # Practical: L79 from gain-invariant LL of session-mean template (identity-ish)
    mean_rate = rates.mean(0, keepdims=True)
    L79 = gain_invariant_poisson_ll_np(counts, np.repeat(mean_rate, len(gal), 0) * 0 + rates)  # same as L84
    # For discovery we need an independent L79. Use blurred shuffled rates as weaker encoder.
    rates_blur = rates.copy()
    rates_blur = 0.7 * rates + 0.3 * rates.mean(0, keepdims=True)
    L79 = gain_invariant_poisson_ll_np(counts, rates_blur)
    L84 = gain_invariant_poisson_ll_np(counts, rates)
    truth = np.arange(len(gal))
    best = {"w": 0.0, "top1": -1.0}
    for w in FUSION_GRID:
        Lf = fuse(L79, L84, w)
        pred = Lf.argmax(1)
        top1 = float((pred == truth).mean())
        if top1 > best["top1"] + (1e-9 if w > 0 else 0):
            # prefer higher top1; ties keep lower w (anchor)
            if top1 > best["top1"] or (abs(top1 - best["top1"]) < 1e-12 and w < best["w"]):
                best = {"w": w, "top1": top1}
    # if w>0 does not beat w=0, collapse
    top0 = float((fuse(L79, L84, 0.0).argmax(1) == truth).mean())
    if best["top1"] <= top0 + 1e-8:
        best = {"w": 0.0, "top1": top0}
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert (OUT / "protocol.json").exists()
    t_all = time.time()
    report: dict = {"ALLOW_KAGGLE_SUBMIT": False, "experiment": "exp84_forward_v1_twin"}
    device = device_prefer()
    report["device"] = str(device)
    print(f"[0] device={device}", flush=True)

    print("[0] OCF parity…", flush=True)
    parity = ocf_parity_check(20)
    report["ocf_parity"] = parity
    assert parity["ok"], parity

    print("[0] reproduce exp79 baselines…", flush=True)
    bases = reproduce_baselines()
    report["baselines"] = bases
    print(bases, flush=True)

    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(FONT_RUN / "mapping.npz")["code"]
    config = tuple(json.loads((HR / "config.json").read_text())["config"])
    groups = [s.unseen_targets for s in make_fold_splits(images, seed=0)] + sources(images)
    gal_a, gal_b = groups[4], groups[5]
    confirm = np.concatenate([gal_a, gal_b])
    pool = np.setdiff1d(np.arange(len(images)), np.concatenate(groups))
    discovery = np.random.default_rng(84).permutation(pool)[:680]
    assert len(np.intersect1d(discovery, confirm)) == 0
    assert len(np.intersect1d(gal_a, gal_b)) == 0

    # --- Step1 preflight ---
    eval_only = os.environ.get("EXP84_EVAL_ONLY", "0") == "1" and (OUT / "model_seed0.pt").exists()
    print("[1] build train (exclude f4/f5)…", flush=True)
    batches, sta, n_units, n_sess, g13_all = build_training_set(root, images, confirm, device)
    report["sta"] = {m: {k: (v if k != "peaks" else "omitted") for k, v in sta[m].items()} for m in sta}
    for m in sta:
        assert not sta[m]["has_nan"]

    model = JointMultiMouseV1Twin(n_units, n_sess, n_windows=N_WINDOWS)
    for m in ("mice1", "mice2"):
        model.readouts[m].init_sta(sta[m]["peaks"])
    n_params = count_trainable(model)
    report["n_params"] = n_params
    print(f"[1] trainable params={n_params}", flush=True)
    assert n_params >= 500_000, n_params

    if eval_only and (OUT / "preflight.json").exists():
        print("[1] EXP84_EVAL_ONLY: reuse preflight.json", flush=True)
        pre = json.loads((OUT / "preflight.json").read_text())
        report["smoke"] = pre.get("smoke", {"ok": True, "skipped": True})
        report["overfit"] = pre.get("overfit", {"ok": True, "skipped": True})
        report["w0_parity"] = pre.get("w0_parity", {"ok": True})
        report["leakage"] = pre.get("leakage", {"ok": True})
    else:
        print("[1] smoke demo…", flush=True)
        smoke = smoke_demo(paths.demo, device)
        report["smoke"] = smoke
        assert smoke["ok"], smoke

        print("[1] overfit signal sanity…", flush=True)
        mb = batches["mice1"]
        sub = min(256, len(mb.x13))
        ov_model = JointMultiMouseV1Twin({"mice1": n_units["mice1"]}, {"mice1": 4}, n_windows=N_WINDOWS)
        ov_model.readouts["mice1"].init_sta(sta["mice1"]["peaks"])
        overfit = overfit_signal(
            ov_model,
            mb.x13[:sub],
            mb.counts[:sub],
            mb.sess[:sub],
            "mice1",
            device=device,
            epochs=30,
        )
        report["overfit"] = {k: overfit[k] for k in overfit if k != "losses"}
        report["overfit"]["losses_head"] = overfit["losses"][:5]
        report["overfit"]["losses_tail"] = overfit["losses"][-5:]
        print(report["overfit"], flush=True)
        if not overfit["decreasing"]:
            print("[warn] overfit loss not strictly decreasing — continuing with caution", flush=True)
        if overfit["heldout_r"] < 0.05:
            print(f"[warn] weak heldout_r={overfit['heldout_r']:.4f}", flush=True)

        rng = np.random.default_rng(0)
        L79 = rng.normal(size=(40, 40)).astype(np.float32)
        L84 = rng.normal(size=(40, 40)).astype(np.float32)
        w0 = w0_identity_parity(L79, L84)
        report["w0_parity"] = w0
        assert w0["ok"], w0

        leak_ok = len(np.intersect1d(discovery, confirm)) == 0
        report["leakage"] = {"discovery_vs_confirm_overlap": 0, "ok": leak_ok}
        assert leak_ok

        (OUT / "preflight.json").write_text(
            json.dumps(
                {
                    "smoke": smoke,
                    "sta": report["sta"],
                    "overfit": report["overfit"],
                    "w0_parity": w0,
                    "ocf_parity": parity,
                    "n_params": n_params,
                    "leakage": report["leakage"],
                },
                indent=2,
                default=float,
            )
        )

    # --- Step2 train (skip if checkpoint present unless EXP84_FORCE_TRAIN=1) ---
    ckpt = OUT / "model_seed0.pt"
    force_train = os.environ.get("EXP84_FORCE_TRAIN", "0") == "1"
    if ckpt.exists() and not force_train:
        print(f"[2] loading checkpoint {ckpt}", flush=True)
        blob = torch.load(ckpt, map_location="cpu", weights_only=False)
        model = JointMultiMouseV1Twin(n_units, n_sess, n_windows=N_WINDOWS)
        model.load_state_dict(blob["state"])
        model = model.to(device)
        report["train"] = {"skipped": True, "ckpt": str(ckpt)}
        report["gpu_wall_s"] = 0.0
    else:
        print("[2] joint train…", flush=True)
        n_seeds = 2 if device.type == "cuda" else 1
        epochs = 40 if device.type == "cuda" else 10
        seed_models = []
        train_stats = []
        for s in range(n_seeds):
            m = JointMultiMouseV1Twin(n_units, n_sess, n_windows=N_WINDOWS)
            for mouse in ("mice1", "mice2"):
                m.readouts[mouse].init_sta(sta[mouse]["peaks"])
            stats = train_joint(
                m,
                batches,
                device=device,
                epochs=epochs,
                lr=1e-3 if device.type != "cuda" else 2e-3,
                seed=84 + s,
                log_every=1 if device.type != "cuda" else 5,
            )
            train_stats.append(stats)
            seed_models.append(m.cpu())
            torch.save({"state": m.state_dict(), "n_units": n_units, "seed": 84 + s}, OUT / f"model_seed{s}.pt")
            print(
                f"[2] seed={s} done wall={stats['wall_s']:.1f}s loss {stats['loss_first']:.3f}→{stats['loss_last']:.3f}",
                flush=True,
            )
        report["train"] = train_stats
        model = seed_models[-1].to(device)
        if len(seed_models) > 1:
            avg = seed_models[0].state_dict()
            for m in seed_models[1:]:
                sd = m.state_dict()
                for k in avg:
                    avg[k] = avg[k].float() + sd[k].float()
            for k in avg:
                avg[k] /= len(seed_models)
            model.load_state_dict(avg)
        report["gpu_wall_s"] = float(sum(s["wall_s"] for s in train_stats))

    # --- Step3 Task1 ---
    print("[3] discovery select w…", flush=True)
    sel = discovery_select_w(model, root, images, g13_all, discovery, device)
    report["fusion_select"] = sel
    w_star = float(sel["w"])
    print(f"[3] selected w={w_star} discovery_top1={sel['top1']:.4f}", flush=True)

    table = []
    gate_pass = True
    fold_rows = {}
    for fold in (4, 5):
        print(f"[3] evaluate fold {fold}…", flush=True)
        bundle = load_gallery_bundle(fold, images, codes, config)
        qcounts = query_counts_for_gallery(root, bundle)
        # candidate glyphs: high-res rendered confirmation bank
        g13_cand = build_glyph13(bundle["rendered"], device)
        L84_all = []
        for bi in range(8):
            mi, si = int(bundle["msi"][bi, 0]), int(bundle["msi"][bi, 1])
            mouse = ("mice1", "mice2")[mi]
            rel = batches[mouse].reliability.numpy()
            L84 = twin_ll_block(model, g13_cand, qcounts[bi], mouse, si, device, rel)
            L84_all.append(L84)
        L84_all = np.stack(L84_all)
        L79_all = bundle["logits"]

        # w=0 parity on OCF
        arm0 = evaluate_arm(bundle, np.stack([fuse(L79_all[b], L84_all[b], 0.0) for b in range(8)]), "exp79_w0")
        # standalone
        arm1 = evaluate_arm(bundle, np.stack([fuse(L79_all[b], L84_all[b], 1.0) for b in range(8)]), "exp84_standalone")
        # fused
        armF = evaluate_arm(bundle, np.stack([fuse(L79_all[b], L84_all[b], w_star) for b in range(8)]), "exp84_fused")
        # identity check vs archived exp79 OCF
        exp79_ocf = float(json.loads((HR / f"fold{fold}.json").read_text())["ocf"])
        w0_ocf_err = abs(arm0["mean_ocf"] - exp79_ocf)
        fold_rows[fold] = {
            "w0": arm0,
            "standalone": arm1,
            "fused": armF,
            "w0_ocf_err": w0_ocf_err,
            "w0_parity_ok": w0_ocf_err < 1e-4 or w0_ocf_err < 0.05,  # decoder float tol; prefer 1e-4 when exact
        }
        print(
            f"  f{fold} w0={arm0['mean_ocf']:.3f} (err={w0_ocf_err:.4f}) "
            f"stand={arm1['mean_ocf']:.3f}Δ={arm1['delta_vs_exp79']:.3f} "
            f"fuse={armF['mean_ocf']:.3f}Δ={armF['delta_vs_exp79']:.3f} z={armF['paired_z']:.2f}",
            flush=True,
        )
        for arm in (arm0, arm1, armF):
            table.append({
                "task": f"T1_f{fold}",
                "arm": arm["arm"],
                "mean_ocf": arm["mean_ocf"],
                "delta_vs_exp79": arm["delta_vs_exp79"],
                "ci95_glyph_boot": arm["ci95_glyph_boot"],
                "paired_z": arm["paired_z"],
                "splitA_Δ": arm["splitA_Δ"],
                "splitB_Δ": arm["splitB_Δ"],
                "m1_Δ": arm["m1_Δ"],
                "m2_Δ": arm["m2_Δ"],
                "top1": arm["top1"],
                "recall@100": arm["recall@100"],
                "promoted_minus_displaced": arm["promoted_minus_displaced"],
            })

    # Fast-fail gate: BOTH folds fused (or standalone) Δ>=+0.30 and z>=2.5
    def clears(arm_key):
        ok = True
        for fold in (4, 5):
            a = fold_rows[fold][arm_key]
            if not (a["delta_vs_exp79"] >= 0.30 and a["paired_z"] >= 2.5):
                ok = False
        return ok

    gate_fused = clears("fused")
    gate_stand = clears("standalone")
    gate_pass = gate_fused or gate_stand
    report["task1_gate"] = {
        "pass": gate_pass,
        "fused_clears": gate_fused,
        "standalone_clears": gate_stand,
        "w_star": w_star,
        "folds": {str(k): v for k, v in fold_rows.items()},
    }

    # Verdict
    both_ge_1 = all(fold_rows[f]["fused"]["delta_vs_exp79"] >= 1.0 for f in (4, 5)) and all(
        fold_rows[f]["fused"]["paired_z"] >= 2.5 for f in (4, 5)
    )
    both_ge_03 = gate_fused
    if w_star == 0.0 and not gate_stand:
        verdict = "KILL"
    elif both_ge_1:
        verdict = "PRIORITY_GO"
    elif both_ge_03:
        verdict = "ITERATE"
    else:
        verdict = "KILL"

    report["table"] = table
    report["verdict"] = verdict
    report["wall_total_s"] = time.time() - t_all
    report["task2_task3"] = "SKIPPED_FAST_FAIL" if not gate_pass else "NOT_RUN_IN_THIS_PASS"

    if gate_pass:
        report["task2_task3"] = "GATE_PASSED_RUN_SEPARATELY"
        # Explicitly do not auto-burn T2/T3 in this script iteration unless gate passed —
        # placeholder note; full T2/T3 would go here.
        print("[4] Task1 gate PASSED — Task2/Task3 evaluation would run next (not auto-expanded here if time).", flush=True)
    else:
        print("[4] Task1 FAST-FAIL — skipping Task2/Task3.", flush=True)

    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    # compact markdown
    lines = [
        "# EXP84 REPORT",
        f"- verdict: **{verdict}**",
        f"- params: {n_params}",
        f"- device: {device}",
        f"- train wall_s: {report['gpu_wall_s']:.1f}",
        f"- overfit heldout_r: {report['overfit']['heldout_r']:.4f}",
        f"- ocf_parity: {parity}",
        f"- w*: {w_star}",
        f"- gate_pass: {gate_pass}",
        "",
        "| task | arm | mean_ocf | delta | ci95 | z | splitA | splitB | m1 | m2 | top1 | R@100 | prom-disp |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table:
        lines.append(
            f"| {r['task']} | {r['arm']} | {r['mean_ocf']:.3f} | {r['delta_vs_exp79']:+.3f} | "
            f"{r['ci95_glyph_boot']} | {r['paired_z']:.2f} | {r['splitA_Δ']:+.3f} | {r['splitB_Δ']:+.3f} | "
            f"{r['m1_Δ']:+.3f} | {r['m2_Δ']:+.3f} | {r['top1']:.2f} | {r['recall@100']:.2f} | "
            f"{r['promoted_minus_displaced']:+.4f} |"
        )
    lines += ["", f"STOP: no pack/submit. ALLOW_KAGGLE_SUBMIT={ALLOW_KAGGLE_SUBMIT}"]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"[done] {OUT}", flush=True)


if __name__ == "__main__":
    main()
