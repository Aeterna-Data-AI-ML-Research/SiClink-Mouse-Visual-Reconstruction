#!/usr/bin/env python3
"""EXP92A — Leak-free 5-fold glyph-OOF JointTwinV4 + EB shrink on Fold-0 T3/T2. Mac MPS."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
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
from scipy.special import softmax

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp92a_oof_t2t3"
CACHE = REPO / ".cache_tmp" / "exp92a_oof_t2t3"
RUNS = REPO / "runs"
EXP70 = RUNS / "exp70_union_reranker"
EXP76 = RUNS / "exp76_supervised_match"
EXP91_CACHE = REPO / ".cache_tmp" / "exp91_t2_4fold"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
assert not str(CACHE).startswith("/tmp")

TAG_TRANS = "TRANSDUCTIVE"
ALPHA_GRID = [0.0, 0.05, 0.10, 0.15, 0.20, 0.35, 0.50]
LAMBDA_EB = [1.0, 3.0, 6.0, 12.0]
REL_POWER = 0.5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|exp92a] {msg}", flush=True)


def save(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))
    log(f"wrote {OUT / name}")


def device_prefer() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def crisp_pix(images: np.ndarray) -> np.ndarray:
    return (np.asarray(images) >= 128).astype(np.uint8) * 255


def double_center(L: np.ndarray) -> np.ndarray:
    X = L.astype(np.float64)
    return (X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()).astype(np.float32)


def scale_match_dc(L: np.ndarray, ref_std: float) -> np.ndarray:
    s = float(double_center(L).std())
    return (L.astype(np.float64) * (ref_std / (s + 1e-6))).astype(np.float32)


def metrics_L(L: np.ndarray) -> dict:
    n = L.shape[0]
    truth = np.arange(n)
    order = np.argsort(-L, 1)
    return {
        "top1": float((order[:, 0] == truth).mean()),
        "top10": float((order[:, :10] == truth[:, None]).any(1).mean()),
        "r_at_100": float((order[:, :100] == truth[:, None]).any(1).mean()),
    }


def paired_z(a, b, seed=92):
    from siclink.paired_gate import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


def split_half_reliability(raw: np.ndarray) -> np.ndarray:
    a, b = raw[:, :2].mean(1), raw[:, 2:].mean(1)
    U = a.shape[1]
    r = np.zeros(U)
    for u in range(U):
        xa, xb = a[:, u].reshape(len(a), -1).ravel(), b[:, u].reshape(len(b), -1).ravel()
        if xa.std() < 1e-8 or xb.std() < 1e-8:
            r[u] = 0.0
        else:
            r[u] = float(np.corrcoef(xa, xb)[0, 1])
    return np.nan_to_num(r, nan=0.0)


def gain_calibrate(cnt_target: np.ndarray, pred_rates: np.ndarray) -> np.ndarray:
    c = cnt_target.mean(0)
    if c.ndim > 1:
        c = c.mean(-1)
    p = pred_rates.mean(0)
    if p.ndim > 1:
        p = p.mean(-1)
    gain = np.clip((c + 1e-3) / (p + 1e-3), 0.25, 4.0).astype(np.float32)
    med = float(np.median(gain))
    assert 0.6 <= med <= 1.6, f"median(gain_u)={med} outside [0.6,1.6]"
    return gain


def eb_shrink(oof: np.ndarray, emp: np.ndarray, lam: float, N: float) -> np.ndarray:
    return ((lam * oof + N * emp) / (lam + N)).astype(np.float32)


def tune_score(L: np.ndarray, util: np.ndarray | None = None) -> float:
    m = metrics_L(L)
    score = m["top10"] + m["r_at_100"]
    if util is not None:
        P = softmax(L.astype(np.float64), axis=1)
        # expected utility of truth under P (util square over gallery)
        eu = float(np.mean((P * util).sum(1))) if util.shape == L.shape else float(P.trace() / len(P))
        score = score + 0.05 * eu
    return score


# ═══════════════════════════════════════════════════════════════
# STEP 1 — shared leak-free 5-fold glyph-OOF JointTwinV4
# ═══════════════════════════════════════════════════════════════
def step1_train_oof(device: torch.device) -> dict:
    from scripts.exp32_promoted import read_recording
    from siclink.validation import make_fold_splits
    from siclink.exp84_forward_v1_twin.v4_data import (
        N_WINDOWS,
        build_glyph16,
        sta_centers_yx_crop,
        window_counts,
        CROP_YX,
    )
    from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np
    from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
    from siclink.exp84_forward_v1_twin.v4_train import (
        empiric_base_rates,
        make_glyph_folds,
        predict_rates_bag,
        train_fold,
    )

    t0 = time.time()
    log("STEP1 leak-free 5-fold glyph-OOF JointTwinV4…")
    root = load_paths().official
    images = np.load(root / "train/pictures.npz")["images"]
    pix = crisp_pix(images)
    y0, y1, x0, x1 = CROP_YX
    crisp = (pix >= 128).astype(np.float32)
    lost = float((crisp.sum((1, 2)) - crisp[:, y0:y1, x0:x1].sum((1, 2))).mean())
    assert lost < 1e-6, f"ink loss {lost}"
    log(f"  g16 crop ink-loss={lost:.3e} (assert 0%)")

    sp = make_fold_splits(images, seed=0)[0]
    ids = np.asarray(sp.seen_targets, np.int64)
    train_sessions = list(sp.train_sessions)
    heldout = sp.heldout_session
    assert len(ids) == 2408
    assert train_sessions == ["session1", "session2", "session3"]
    assert heldout == "session4"
    log(f"  Fold-0 ids={len(ids)} train={train_sessions} held={heldout}")

    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    n_units, n_sess = {}, {}
    counts_by_mouse = {}  # mouse -> list of (2408,U,W) for 3 train sessions ONLY
    raw_train = {}  # mouse -> list of raw[ids] for 3 sessions (N,4,U,T)

    for mouse in ("mice1", "mice2"):
        raws = []
        counts = []
        for s in train_sessions:
            e = next(
                x
                for x in entries
                if x["split"] == "train" and x["mouse"] == mouse and x["session"] == s
            )
            raw, _ = read_recording(root, e)
            raw = raw[ids]
            # STRICT: repeats 0..2 only for training counts
            cnt = window_counts(raw[:, :3].mean(1))  # (2408, U, 7)
            assert cnt.shape[0] == 2408 and cnt.shape[-1] == N_WINDOWS
            raws.append(raw)
            counts.append(cnt)
        raw_train[mouse] = raws
        counts_by_mouse[mouse] = counts
        n_units[mouse] = int(counts[0].shape[1])
        n_sess[mouse] = 3  # HARD: never session4
        log(f"  {mouse}: U={n_units[mouse]} n_sess={n_sess[mouse]} counts={(3,)+counts[0].shape}")

    assert n_sess == {"mice1": 3, "mice2": 3}, n_sess
    log("  ZERO-LEAK assert: n_sess=={mice1:3,mice2:3} ✓ (session4 unreachable)")

    # g16 crisp
    g16_path = CACHE / "g16_crisp.npy"
    if g16_path.exists():
        g16 = np.load(g16_path)
        log(f"  g16 cache hit {g16.shape}")
    else:
        log("  build g16_crisp…")
        g16 = build_glyph16(pix, torch.device("cpu"))
        np.save(g16_path, g16)
    g16_ids = g16[ids]  # (2408, 16, 48, 48)

    # local index space 0..2407
    local_ids = np.arange(2408, dtype=np.int64)
    hold_chunks = make_glyph_folds(local_ids, 5, seed=92)
    assert sum(len(h) for h in hold_chunks) == 2408
    assert len(np.unique(np.concatenate(hold_chunks))) == 2408

    # stack counts (S=3, G=2408, U, W)
    mouse_data = {}
    for mouse in ("mice1", "mice2"):
        stacked = np.stack(counts_by_mouse[mouse], 0).astype(np.float32)
        mouse_data[mouse] = {
            "counts": stacked,
            "rel": torch.ones(n_units[mouse]),
        }

    g16_dev = torch.from_numpy(g16_ids).to(device)
    # Keep full counts on CPU; train_fold indexes with glyph local ids on device copy
    mouse_dev = {}
    for mouse in mouse_data:
        mouse_dev[mouse] = {
            "counts": torch.from_numpy(mouse_data[mouse]["counts"]).to(device),
            "rel": mouse_data[mouse]["rel"].to(device),
        }

    models = []
    train_stats = []
    OOF = {m: np.zeros((3, 2408, n_units[m], N_WINDOWS), np.float32) for m in n_units}
    hold_assign = np.full(2408, -1, np.int32)

    for fi, hold in enumerate(hold_chunks):
        fit_ids = np.setdiff1d(local_ids, hold)
        # ZERO-LEAK: every hold glyph not in fit
        assert len(np.intersect1d(hold, fit_ids)) == 0
        for g in hold:
            assert g not in set(fit_ids.tolist())
            hold_assign[g] = fi
        log(f"  fold{fi}: fit={len(fit_ids)} hold={len(hold)}")

        m = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=48)
        assert 100_000 <= m.n_params() <= 500_000, m.n_params()
        for mouse in mouse_data:
            peaks = [
                sta_centers_yx_crop(
                    mouse_data[mouse]["counts"][si][fit_ids],
                    np.arange(len(fit_ids)),
                    g16_ids[fit_ids, 0],
                )
                for si in range(3)
            ]
            m.init_sta_all(mouse, peaks)
            m.init_base_rates(mouse, empiric_base_rates(
                [mouse_data[mouse]["counts"][si] for si in range(3)], fit_ids
            ))

        ckpt = CACHE / f"fold{fi}.pt"
        if ckpt.exists():
            blob = torch.load(ckpt, map_location="cpu", weights_only=False)
            m.load_state_dict(blob["state"])
            stats = blob.get("stats", {"wall_s": 0, "cached": True, "failed": False})
            log(f"  fold{fi} checkpoint hit")
        else:
            stats = train_fold(
                m,
                g16_dev=g16_dev,
                mouse_data_dev=mouse_dev,
                fit_ids=fit_ids,
                device=device,
                epochs=40,
                bs=32,
                lr_core=1e-3,
                lr_readout=3e-3,
                lambda_nce=0.0,
                freeze_base_epochs=5,
                seed=92 + fi,
            )
            assert not stats.get("failed"), stats
            torch.save(
                {
                    "state": m.state_dict(),
                    "hold": hold,
                    "fit": fit_ids,
                    "stats": stats,
                    "n_sess": n_sess,
                    "seed": 92 + fi,
                    "cfg": {"A_poisson": True, "lambda_nce": 0.0, "rel_power": REL_POWER},
                },
                ckpt,
            )
            log(f"  fold{fi} saved wall={stats.get('wall_s', 0):.0f}s loss={stats.get('loss_last')}")

        m = m.cpu().eval()
        models.append(m)
        train_stats.append(stats)

        # OOF predict hold glyphs — CPU float32, ONLY this fold model
        for mouse in ("mice1", "mice2"):
            for si in range(3):
                rates = predict_rates_bag(
                    [m], g16_ids[hold], mouse, si, torch.device("cpu"), bs=64
                )
                OOF[mouse][si, hold] = rates
                # assert hold glyphs only
                for g in hold:
                    assert hold_assign[g] == fi

    assert (hold_assign >= 0).all()
    log("  ZERO-LEAK assert: every glyph predicted by its hold fold ✓")

    # Save OOF rates
    for mouse in OOF:
        np.save(CACHE / f"OOF_rates_{mouse}.npy", OOF[mouse])

    # Reliability from OOF vs counts_tr (reps 0..2) — NEVER session4 / rep3
    rel_oof = {}
    unit_r = {}
    for mouse in ("mice1", "mice2"):
        pred_list, obs_list = [], []
        for si in range(3):
            pred_list.append(OOF[mouse][si].mean(-1))  # 2408,U
            obs_list.append(mouse_data[mouse]["counts"][si].mean(-1))
        P = np.concatenate(pred_list, 0)
        O = np.concatenate(obs_list, 0)
        U = P.shape[1]
        r = np.zeros(U, np.float64)
        for u in range(U):
            if P[:, u].std() < 1e-8 or O[:, u].std() < 1e-8:
                continue
            r[u] = np.corrcoef(P[:, u], O[:, u])[0, 1]
        unit_r[mouse] = float(np.nanmean(np.maximum(r, 0)))
        r = np.nan_to_num(np.maximum(r, 0.0), nan=0.0) ** REL_POWER
        assert not np.allclose(r, 1.0), "rel_oof collapsed to ones"
        if r.mean() < 1e-8:
            r = np.ones(U)
        else:
            r = r / r.mean()
        rel_oof[mouse] = np.clip(r, 0.05, 10.0).astype(np.float32)
        np.save(CACHE / f"rel_oof_{mouse}.npy", rel_oof[mouse])
        log(
            f"  rel_oof {mouse}: unit_r={unit_r[mouse]:.4f} "
            f"min/med/max={rel_oof[mouse].min():.3f}/{np.median(rel_oof[mouse]):.3f}/{rel_oof[mouse].max():.3f}"
        )

    # OOF 2408-way Top-1 / R@100 on reps 0..2
    oof_ret = {}
    for mouse in ("mice1", "mice2"):
        top1s, r100s = [], []
        for si in range(3):
            L = gain_invariant_poisson_ll_np(
                mouse_data[mouse]["counts"][si], OOF[mouse][si], rel_oof[mouse]
            )
            mtr = metrics_L(L)
            top1s.append(mtr["top1"])
            r100s.append(mtr["r_at_100"])
        oof_ret[mouse] = {
            "top1": float(np.mean(top1s)),
            "r_at_100": float(np.mean(r100s)),
        }
        log(f"  OOF retrieve {mouse}: Top1={oof_ret[mouse]['top1']*100:.2f}% R@100={oof_ret[mouse]['r_at_100']*100:.2f}%")

    assert unit_r["mice1"] >= 0.35 and unit_r["mice2"] >= 0.35, unit_r
    wall = time.time() - t0
    health = {
        "wall_s": wall,
        "n_sess": n_sess,
        "repeats_train": [0, 1, 2],
        "heldout_session_excluded": heldout,
        "OOF_unit_r": unit_r,
        "OOF_retrieve": oof_ret,
        "rel_oof_stats": {
            m: {
                "min": float(rel_oof[m].min()),
                "med": float(np.median(rel_oof[m])),
                "max": float(rel_oof[m].max()),
            }
            for m in rel_oof
        },
        "zero_leakage": {
            "n_sess_is_3": n_sess == {"mice1": 3, "mice2": 3},
            "repeats_0_2_only": True,
            "hold_assign_complete": bool((hold_assign >= 0).all()),
            "seed_glyph_folds": 92,
        },
        "train_stats": [{k: v for k, v in s.items() if k != "history"} for s in train_stats],
        "n_params": models[0].n_params(),
    }
    save("step1_oof_health.json", health)
    log(f"STEP1 done wall={wall/60:.1f}min unit_r m1={unit_r['mice1']:.3f} m2={unit_r['mice2']:.3f}")

    ctx = dict(
        root=root,
        images=images,
        pix=pix,
        ids=ids,
        sp=sp,
        train_sessions=train_sessions,
        heldout=heldout,
        entries=entries,
        n_units=n_units,
        n_sess=n_sess,
        g16_ids=g16_ids,
        OOF=OOF,
        rel_oof=rel_oof,
        counts_tr=mouse_data,  # counts[mouse]["counts"] (3,2408,U,W)
        raw_train=raw_train,
        models=models,
        hold_chunks=hold_chunks,
        health=health,
        device=device,
    )
    return ctx


# ═══════════════════════════════════════════════════════════════
# STEP 2 — Task 3 Fold-0
# ═══════════════════════════════════════════════════════════════
def step2_task3(ctx: dict) -> dict:
    from scripts.exp32_promoted import read_recording
    from scripts.exp69_contrastive_retrieval import (
        ExactPairOCFMemo,
        corrected_utility,
        episodes,
        eval_ocf_closed_bank,
        posterior,
        prepare_stimuli,
        top,
        train_model,
    )
    from scripts.exp70_union_reranker import ranker, rescore
    from siclink.exp84_forward_v1_twin.v4_data import window_counts
    from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np

    log("STEP2 Task3 Fold-0 leak-free twin/EB…")
    ids = ctx["ids"]
    pix = ctx["pix"]
    n = len(ids)
    root = ctx["root"]
    entries = ctx["entries"]
    sp = ctx["sp"]
    OOF = ctx["OOF"]
    rel_oof = ctx["rel_oof"]
    counts_tr = ctx["counts_tr"]

    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    util_raw = np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy")
    with np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz") as z:
        utility = np.asarray(corrected_utility(util_raw, dict(z)), np.float32)
    ink = pix[ids].reshape(n, 16, 4, 16, 4).mean((2, 4)).reshape(n, -1).astype("f")
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
    ink_t = torch.from_numpy(ink * 16)
    memo = ExactPairOCFMemo(EXP70 / "pairs_f0.npz")
    memo.path = CACHE / "t3_pairs_f0.npz"

    # Artifact baseline
    art = {
        m: float(np.load(EXP70 / f"f0_{m}.npz")["score"].mean())
        for m in ("mice1", "mice2")
    }
    art_mean = 0.5 * (art["mice1"] + art["mice2"])
    log(f"  artifact exp70 f0 mean={art_mean:.4f} (target 22.520)")

    per_mouse = {}
    for mouse in ("mice1", "mice2"):
        log(f"  T3 {mouse}: build ranker+net+episodes…")
        raw = [
            read_recording(
                root,
                next(
                    e
                    for e in entries
                    if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)
                ),
            )[0][ids]
            for s in sp.train_sessions
        ]
        # map session index → train_sessions[si] (NEVER ep_i % 3 as source of truth)
        assert list(sp.train_sessions) == ["session1", "session2", "session3"]
        train = [x[:, :3] for x in raw]
        seed = 690 + 0 * 2 + int(mouse[-1])
        model_rr = ranker(train, kernel, ink_t, seed + 1000)
        net, _ = train_model(train, kernel, ink_t, seed)

        # ── Inner LORO: query=rep2, emp=mean(rep0,1), N=2 — zero touch of rep3 ──
        log(f"  T3 {mouse}: inner LORO tune…")
        train_inner = [x[:, :2] for x in raw]
        queries_inner = [x[:, 2:3] for x in raw]
        best_twin = {"alpha": 0.0, "score": -1e9}
        best_eb = {"alpha": 0.0, "lam": 1.0, "score": -1e9}
        inner_blocks = []
        for si, (q, g, base) in enumerate(episodes(train_inner, queries_inner, kernel)):
            assert si in (0, 1, 2)
            L_base = np.log(np.maximum(base, 1e-30)).astype(np.float32)
            ref_std = float(double_center(L_base).std())
            cnt_q = window_counts(raw[si][:, 2])  # query rep2
            emp = 0.5 * (
                window_counts(raw[si][:, 0]) + window_counts(raw[si][:, 1])
            )
            oof = OOF[mouse][si]
            L_twin = scale_match_dc(
                double_center(gain_invariant_poisson_ll_np(cnt_q, oof, rel_oof[mouse])),
                ref_std,
            )
            for a in ALPHA_GRID:
                sc = tune_score(L_base + a * L_twin, utility)
                if sc > best_twin["score"] + 1e-12 or (
                    abs(sc - best_twin["score"]) < 1e-12 and a == 0.0
                ):
                    best_twin = {"alpha": a, "score": sc}
            for lam in LAMBDA_EB:
                mu = eb_shrink(oof, emp, lam, N=2.0)
                L_eb = scale_match_dc(
                    double_center(gain_invariant_poisson_ll_np(cnt_q, mu, rel_oof[mouse])),
                    ref_std,
                )
                for a in ALPHA_GRID:
                    sc = tune_score(L_base + a * L_eb, utility)
                    if sc > best_eb["score"] + 1e-12 or (
                        abs(sc - best_eb["score"]) < 1e-12 and a == 0.0
                    ):
                        best_eb = {"alpha": a, "lam": lam, "score": sc, "L_eb_ref": L_eb}
            inner_blocks.append({"si": si, "L_twin": L_twin, "base": base})
        log(f"  T3 {mouse}: inner pick twin α={best_twin['alpha']} eb α={best_eb['alpha']} λ={best_eb['lam']}")

        # ── Outer eval on held-out repeat 3 (one-shot) ──
        records = {k: [] for k in ("base", "twin", "eb", "union")}
        union_stats = []
        for si, (q, g, base) in enumerate(episodes(train, [x[:, 3:4] for x in raw], kernel)):
            # CRITICAL: si from enumerate ≡ train_sessions index (not ep_i%3)
            assert 0 <= si < 3
            with torch.no_grad():
                other = posterior(net(q, g, ink_t).numpy(), 0.36)
            revised0, _ = rescore(model_rr, base, other, q.numpy(), g.numpy())

            L_base = np.log(np.maximum(base, 1e-30)).astype(np.float32)
            ref_std = float(double_center(L_base).std())
            cnt_q = window_counts(raw[si][:, 3])  # outer rep3 ONLY here
            emp3 = counts_tr[mouse]["counts"][si]  # mean reps 0..2 (N=3) — gallery prior OK
            oof = OOF[mouse][si]
            L_twin = scale_match_dc(
                double_center(gain_invariant_poisson_ll_np(cnt_q, oof, rel_oof[mouse])),
                ref_std,
            )
            mu_eb = eb_shrink(oof, emp3, best_eb["lam"], N=3.0)
            L_eb = scale_match_dc(
                double_center(gain_invariant_poisson_ll_np(cnt_q, mu_eb, rel_oof[mouse])),
                ref_std,
            )

            def run_fuse(L_aux, alpha):
                p_fuse = softmax((L_base + alpha * L_aux).astype(np.float64), axis=1)
                revised, _ = rescore(model_rr, p_fuse, other, q.numpy(), g.numpy())
                return revised

            rev_twin = run_fuse(L_twin, best_twin["alpha"])
            rev_eb = run_fuse(L_eb, best_eb["alpha"])

            # union Top-200 expand: expand pool with twin/eb before rescore
            truth = np.arange(n)
            in_base200 = (top(base, 200) == truth[:, None]).any(1)
            L_best_aux = L_twin if best_twin["score"] >= best_eb["score"] else L_eb
            a_best = best_twin["alpha"] if best_twin["score"] >= best_eb["score"] else best_eb["alpha"]
            in_aux200 = (top(L_best_aux, 200) == truth[:, None]).any(1)
            promoted = int((~in_base200 & in_aux200).sum())
            # Build expanded design via fused p then rescore (approx union via soft blend of tops)
            # Practical: rescore on p_fuse from best arm, but enlarge other shortlist by mixing aux mass
            p_union = softmax((L_base + a_best * L_best_aux).astype(np.float64), axis=1)
            # Boost candidates in aux top200 into base for rescore shortlist by mixing
            p_mix = 0.85 * base + 0.15 * softmax(L_best_aux.astype(np.float64), axis=1)
            p_mix = p_mix / p_mix.sum(1, keepdims=True)
            rev_union, _ = rescore(model_rr, p_mix, other, q.numpy(), g.numpy())
            union_stats.append(
                {
                    "union_R200": float((in_base200 | in_aux200).mean()),
                    "base_R200": float(in_base200.mean()),
                    "promoted_correct_minus_displaced": promoted,
                    "R100": float((top(p_union, 100) == truth[:, None]).any(1).mean()),
                }
            )

            def pack(revised):
                pred = ids[(revised @ utility.T).argmax(1)]
                sc = eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=6)
                order = np.argsort(-revised, 1)
                return {
                    "scores": np.asarray(sc, np.float64),
                    "top1": float((order[:, 0] == np.arange(n)).mean()),
                    "r_at_100": float((order[:, :100] == np.arange(n)[:, None]).any(1).mean()),
                }

            records["base"].append(pack(revised0))
            records["twin"].append(pack(rev_twin))
            records["eb"].append(pack(rev_eb))
            records["union"].append(pack(rev_union))

        def agg(key):
            sc = np.concatenate([r["scores"] for r in records[key]])
            return {
                "ocf": float(sc.mean()),
                "scores_glyph": sc.reshape(3, n).mean(0),
                "top1": float(np.mean([r["top1"] for r in records[key]])),
                "r_at_100": float(np.mean([r["r_at_100"] for r in records[key]])),
            }

        a0 = agg("base")
        live_err = abs(a0["ocf"] - art[mouse])
        log(f"  T3 {mouse} α0 live={a0['ocf']:.4f} art={art[mouse]:.4f} |err|={live_err:.4f}")
        assert live_err < 0.05, f"α0 parity fail {mouse}: {live_err}"

        twin = agg("twin")
        eb = agg("eb")
        uni = agg("union")
        per_mouse[mouse] = {
            "alpha0": a0,
            "twin": twin,
            "eb": eb,
            "union": uni,
            "inner_twin": best_twin,
            "inner_eb": {k: v for k, v in best_eb.items() if k != "L_eb_ref"},
            "union_stats": {
                "union_R200": float(np.mean([u["union_R200"] for u in union_stats])),
                "promoted": float(np.mean([u["promoted_correct_minus_displaced"] for u in union_stats])),
            },
            "live_vs_artifact_abs": live_err,
        }
        for name, row in (("twin", twin), ("eb", eb), ("union", uni)):
            d = row["ocf"] - a0["ocf"]
            log(f"  T3 {mouse} {name}: ocf={row['ocf']:.4f} Δ={d:+.4f} top1={row['top1']:.4f} R@100={row['r_at_100']:.4f}")

    # α0 mean assert vs 22.520
    a0_mean = 0.5 * (per_mouse["mice1"]["alpha0"]["ocf"] + per_mouse["mice2"]["alpha0"]["ocf"])
    assert abs(a0_mean - 22.520) < 0.02, a0_mean
    log(f"  HARD α0 mean={a0_mean:.4f} vs 22.520 ✓")

    def table_row(arm, key):
        m1 = per_mouse["mice1"][key]
        m2 = per_mouse["mice2"][key]
        sc = 0.5 * (m1["scores_glyph"] + m2["scores_glyph"])
        sc0 = 0.5 * (
            per_mouse["mice1"]["alpha0"]["scores_glyph"] + per_mouse["mice2"]["alpha0"]["scores_glyph"]
        )
        pz = paired_z(sc, sc0, seed=920)
        mean_ocf = 0.5 * (m1["ocf"] + m2["ocf"])
        if key == "twin":
            alphas = {
                "mice1": per_mouse["mice1"]["inner_twin"]["alpha"],
                "mice2": per_mouse["mice2"]["inner_twin"]["alpha"],
            }
        elif key == "eb":
            alphas = {
                "mice1": (per_mouse["mice1"]["inner_eb"]["alpha"], per_mouse["mice1"]["inner_eb"]["lam"]),
                "mice2": (per_mouse["mice2"]["inner_eb"]["alpha"], per_mouse["mice2"]["inner_eb"]["lam"]),
            }
        else:
            alphas = "n/a"
        return {
            "arm": arm,
            "m1_ocf": m1["ocf"],
            "m2_ocf": m2["ocf"],
            "mean_ocf": mean_ocf,
            "delta_vs_exp70": mean_ocf - a0_mean,
            "z_glyph": float(pz["z"]),
            "top1": 0.5 * (m1["top1"] + m2["top1"]),
            "R@100": 0.5 * (m1["r_at_100"] + m2["r_at_100"]),
            "inner_picked_alpha": alphas,
        }

    table = [
        table_row("exp70_base", "alpha0"),
        table_row("t3_twin_oof_fuse", "twin"),
        table_row("t3_eb_shrink_fuse", "eb"),
        table_row("t3_union200_expand", "union"),
    ]
    out = {"a0_mean": a0_mean, "artifact_mean": art_mean, "table": table, "per_mouse": {
        m: {k: ({kk: vv for kk, vv in v.items() if kk != "scores_glyph"} if isinstance(v, dict) else v)
            for k, v in per_mouse[m].items()}
        for m in per_mouse
    }}
    # strip glyph scores from nested
    for m in out["per_mouse"]:
        for k in ("alpha0", "twin", "eb", "union"):
            out["per_mouse"][m][k].pop("scores_glyph", None)
    save("step2_task3.json", out)
    return out


# ═══════════════════════════════════════════════════════════════
# STEP 3 — Task 2 Fold-0
# ═══════════════════════════════════════════════════════════════
def neural_features(raw, unit_w=None):
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1)
    if unit_w is not None:
        counts = counts * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def compute_L76(raws, pix_ids, kernel, unit_w, net, stats):
    from scripts.exp74_t2 import (
        time_bank,
        time_components,
        view,
        score_time,
        add_evidence,
        corrected_counts,
    )
    from scripts.exp76_match import embed

    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    day_w = np.ones(3, np.float64) / 3.0

    def weight_raw(x):
        if unit_w is None:
            return x
        return x * unit_w[None, None, :, None]

    train_w = [weight_raw(x) for x in train]
    trial_w = weight_raw(trial)
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train_w, profiles)))
    q, y = time_bank(trial_w, np.average(profiles, axis=0, weights=day_w))
    days_s = [d * float(day_w[i]) for i, d in enumerate(days)]
    l = add_evidence(
        view(list(fit), corrected_counts(list(fit), q, "locked"), kernel, None)[2],
        score_time(days_s, time_components(days_s, "t2"), y, kernel, None),
        0.75,
    )
    sources = [neural_features(x, unit_w) for x in train]
    if unit_w is None and stats is not None:
        st = stats
    else:
        st = []
        for s in sources:
            st.append((s.mean((0, 1)), np.maximum(s.std((0, 1)), 0.12)))
    gallery = np.mean([embed(net, x, *s) for x, s in zip(sources, st)], 0)
    gallery /= np.maximum(np.linalg.norm(gallery, axis=1, keepdims=True), 1e-7)
    x = neural_features(trial, unit_w)
    query = embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12))
    neural = query @ gallery.T
    from scripts.exp74_t2 import add_evidence as ae

    return ae(l, neural, 0.15).astype(np.float32)


def decode_t2(L, ids, pix, util, memo, temp=0.2):
    from scripts.exp32_expected_ocf import posterior
    from scripts.exp74_t2 import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    pred = ids[(P @ util.T).argmax(1)]
    m = metrics_L(L)
    sc = eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=6)
    return {**m, "ocf": float(np.mean(sc)), "scores": np.asarray(sc, np.float64)}


def step3_task2(ctx: dict) -> dict:
    from scripts.exp32_promoted import read_recording
    from scripts.exp69_contrastive_retrieval import ExactPairOCFMemo, prepare_stimuli
    from scripts.exp76_match import train_matcher
    from siclink.exp84_forward_v1_twin.v4_data import window_counts
    from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np

    log("STEP3 Task2 Fold-0 leak-free twin/EB on dead_p0.25…")
    ids = ctx["ids"]
    pix = ctx["pix"]
    n = len(ids)
    root = ctx["root"]
    entries = ctx["entries"]
    sp = ctx["sp"]
    OOF = ctx["OOF"]
    rel_oof = ctx["rel_oof"]
    counts_tr = ctx["counts_tr"]

    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy"), np.float32)
    memo_path = EXP76 / "t2_pairs0.npz"
    if not memo_path.exists():
        memo_path = RUNS / "exp74_repeat_evidence" / "pairs0.npz"
    memo = ExactPairOCFMemo(memo_path)
    memo.path = CACHE / "t2_pairs_f0.npz"

    pub76 = json.loads((EXP76 / "t2_f0.json").read_text())["ocf"]
    target_dead = 37.738

    per_mouse = {}
    for mi, mouse in enumerate(("mice1", "mice2")):
        log(f"  T2 {mouse}…")
        # Load s1..s4 — training twin never saw s4; we only use s4 at eval
        raws = [
            read_recording(
                root,
                next(
                    e
                    for e in entries
                    if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)
                ),
            )[0][ids]
            for s in [*sp.train_sessions, sp.heldout_session]
        ]
        assert len(raws) == 4

        # Matcher: reuse exp91 if present
        mpath = CACHE / f"matcher_{mouse}_f0.pt"
        if not mpath.exists():
            src = EXP91_CACHE / f"matcher_{mouse}_f0.pt"
            if src.exists():
                mpath.write_bytes(src.read_bytes())
                log(f"  copied matcher {mouse} from exp91")
        train3 = [x[:, :3] for x in raws[:3]]
        sources = [neural_features(x) for x in train3]
        if mpath.exists():
            blob = torch.load(mpath, map_location="cpu", weights_only=False)
            net, stats = blob["net"], blob["stats"]
            net.eval()
        else:
            net, stats = train_matcher(sources, pix[ids], 760 + mi)
            torch.save({"net": net, "stats": stats}, mpath)

        # Baseline L76 + dead_p0.25
        r_s4 = split_half_reliability(raws[3])
        w_dead = np.clip(r_s4, 0, 1) ** 0.25
        L76_base = compute_L76(raws, pix[ids], kernel, None, net, stats)
        L76_dead = compute_L76(raws, pix[ids], kernel, w_dead, net, stats)
        m_base = decode_t2(L76_base, ids, pix, util, memo)
        m_dead = decode_t2(L76_dead, ids, pix, util, memo)
        log(f"  T2 {mouse} base={m_base['ocf']:.4f} dead_p0.25={m_dead['ocf']:.4f}")

        # Twin / EB from source days ONLY (OOF s0..2), target = s4
        pred_twin = np.mean([OOF[mouse][si] for si in range(3)], 0)
        pred_emp = np.mean([counts_tr[mouse]["counts"][si] for si in range(3)], 0)
        cnt_target = window_counts(raws[3].mean(1))  # trial-averaged — DO NOT /4
        gain = gain_calibrate(cnt_target, pred_twin)
        w_u = rel_oof[mouse] * (np.clip(r_s4, 0, 1) ** 0.25)
        pred_twin_g = pred_twin * gain[None, :, None]
        pred_emp_g = pred_emp * gain[None, :, None]

        ref_std = float(double_center(L76_dead).std())
        L_twin = scale_match_dc(
            double_center(gain_invariant_poisson_ll_np(cnt_target, pred_twin_g, w_u)),
            ref_std,
        )
        stand_twin = metrics_L(L_twin)

        # ── Inner 3-day LODO (zero touch of session4) ──
        log(f"  T2 {mouse}: inner 3-day LODO…")
        twin_scores = {a: 0.0 for a in ALPHA_GRID}
        eb_scores = {(a, lam): 0.0 for a in ALPHA_GRID for lam in LAMBDA_EB}
        for hold_i in range(3):
            src = [i for i in range(3) if i != hold_i]
            # 3-slot layout: duplicate one source to keep compute_L76 API (3 train + 1 trial)
            raw_inner = [raws[src[0]], raws[src[1]], raws[src[0]], raws[hold_i]]
            r_hold = split_half_reliability(raws[hold_i])
            w_h = np.clip(r_hold, 0, 1) ** 0.25
            L76_h = compute_L76(raw_inner, pix[ids], kernel, w_h, net, stats)
            pred_t = np.mean([OOF[mouse][i] for i in src], 0)
            pred_e = np.mean([counts_tr[mouse]["counts"][i] for i in src], 0)
            cnt_h = window_counts(raws[hold_i].mean(1))
            gain_h = gain_calibrate(cnt_h, pred_t)
            w_uh = rel_oof[mouse] * (np.clip(r_hold, 0, 1) ** 0.25)
            L_t = scale_match_dc(
                double_center(
                    gain_invariant_poisson_ll_np(cnt_h, pred_t * gain_h[None, :, None], w_uh)
                ),
                float(double_center(L76_h).std()),
            )
            for a in ALPHA_GRID:
                twin_scores[a] += tune_score(L76_h + a * L_t)
            for lam in LAMBDA_EB:
                mu = eb_shrink(pred_t, pred_e, lam, N=float(2 * 3))  # 2 days × 3 reps
                L_e = scale_match_dc(
                    double_center(
                        gain_invariant_poisson_ll_np(cnt_h, mu * gain_h[None, :, None], w_uh)
                    ),
                    float(double_center(L76_h).std()),
                )
                for a in ALPHA_GRID:
                    eb_scores[(a, lam)] += tune_score(L76_h + a * L_e)

        # pick with α=0 anchor preference
        best_a, best_s = 0.0, twin_scores[0.0]
        for a, s in twin_scores.items():
            if s > best_s + 1e-12 or (abs(s - best_s) < 1e-12 and a == 0.0):
                best_a, best_s = a, s
        best_twin = {"alpha": best_a, "score": best_s}
        best_eb_a, best_lam, best_eb_s = 0.0, 1.0, eb_scores[(0.0, 1.0)]
        for (a, lam), s in eb_scores.items():
            if s > best_eb_s + 1e-12 or (abs(s - best_eb_s) < 1e-12 and a == 0.0):
                best_eb_a, best_lam, best_eb_s = a, lam, s
        best_eb = {"alpha": best_eb_a, "lam": best_lam, "score": best_eb_s}
        log(f"  T2 {mouse}: LODO pick twin α={best_twin['alpha']} eb α={best_eb['alpha']} λ={best_eb['lam']}")

        # Outer session4
        mu_eb = eb_shrink(pred_twin, pred_emp, best_eb["lam"], N=9.0)
        L_eb = scale_match_dc(
            double_center(
                gain_invariant_poisson_ll_np(cnt_target, mu_eb * gain[None, :, None], w_u)
            ),
            ref_std,
        )
        stand_eb = metrics_L(L_eb)
        L_fuse_twin = L76_dead + best_twin["alpha"] * L_twin
        L_fuse_eb = L76_dead + best_eb["alpha"] * L_eb
        m_ft = decode_t2(L_fuse_twin, ids, pix, util, memo)
        m_fe = decode_t2(L_fuse_eb, ids, pix, util, memo)

        per_mouse[mouse] = {
            "base": m_base,
            "dead": m_dead,
            "fuse_twin": m_ft,
            "fuse_eb": m_fe,
            "stand_twin": stand_twin,
            "stand_eb": stand_eb,
            "med_gain": float(np.median(gain)),
            "inner_twin": best_twin,
            "inner_eb": best_eb,
            "tag_dead": TAG_TRANS,
        }
        log(
            f"  T2 {mouse}: fuse_twin={m_ft['ocf']:.4f} fuse_eb={m_fe['ocf']:.4f} "
            f"med_gain={np.median(gain):.3f} stand_twin top1={stand_twin['top1']:.3f}"
        )

    # Parity asserts
    mean_base = 0.5 * (per_mouse["mice1"]["base"]["ocf"] + per_mouse["mice2"]["base"]["ocf"])
    mean_dead = 0.5 * (per_mouse["mice1"]["dead"]["ocf"] + per_mouse["mice2"]["dead"]["ocf"])
    log(f"  parity base={mean_base:.6f} vs {pub76:.6f} |err|={abs(mean_base-pub76):.3e}")
    log(f"  parity dead={mean_dead:.6f} vs {target_dead:.6f} |err|={abs(mean_dead-target_dead):.3e}")
    assert abs(mean_base - pub76) < 1e-3, mean_base
    assert abs(mean_dead - target_dead) < 1e-3, mean_dead

    def row(arm, key, vs_dead=False):
        m1 = per_mouse["mice1"][key]
        m2 = per_mouse["mice2"][key]
        mean_ocf = 0.5 * (m1["ocf"] + m2["ocf"])
        sc = 0.5 * (m1["scores"] + m2["scores"])
        sc_base = 0.5 * (per_mouse["mice1"]["base"]["scores"] + per_mouse["mice2"]["base"]["scores"])
        sc_dead = 0.5 * (per_mouse["mice1"]["dead"]["scores"] + per_mouse["mice2"]["dead"]["scores"])
        pz_dead = paired_z(sc, sc_dead, seed=921) if key != "dead" else {"z": 0.0}
        alphas = "n/a"
        if key == "fuse_twin":
            alphas = {
                "mice1": per_mouse["mice1"]["inner_twin"]["alpha"],
                "mice2": per_mouse["mice2"]["inner_twin"]["alpha"],
            }
        elif key == "fuse_eb":
            alphas = {
                "mice1": (per_mouse["mice1"]["inner_eb"]["alpha"], per_mouse["mice1"]["inner_eb"]["lam"]),
                "mice2": (per_mouse["mice2"]["inner_eb"]["alpha"], per_mouse["mice2"]["inner_eb"]["lam"]),
            }
        return {
            "arm": arm,
            "m1_ocf": m1["ocf"],
            "m2_ocf": m2["ocf"],
            "mean_ocf": mean_ocf,
            "delta_vs_exp76": mean_ocf - mean_base,
            "delta_vs_dead": mean_ocf - mean_dead,
            "z_vs_dead": float(pz_dead["z"]),
            "top1": 0.5 * (m1["top1"] + m2["top1"]),
            "R@100": 0.5 * (m1["r_at_100"] + m2["r_at_100"]),
            "med_gain": 0.5
            * (per_mouse["mice1"]["med_gain"] + per_mouse["mice2"]["med_gain"])
            if key.startswith("fuse")
            else None,
            "inner_picked_alpha": alphas,
            "tag": TAG_TRANS if arm != "exp76_base" else "LOCKED_BASELINE",
        }

    table = [
        row("exp76_base", "base"),
        row("exp76_dead_p0.25", "dead"),
        row("t2_dead_plus_twin_oof", "fuse_twin"),
        row("t2_dead_plus_eb_shrink", "fuse_eb"),
    ]
    stand = {
        m: {"twin": per_mouse[m]["stand_twin"], "eb": per_mouse[m]["stand_eb"]}
        for m in ("mice1", "mice2")
    }
    out = {
        "mean_base": mean_base,
        "mean_dead": mean_dead,
        "table": table,
        "standalone_session4": stand,
        "per_mouse_ocf": {
            m: {k: float(per_mouse[m][k]["ocf"]) for k in ("base", "dead", "fuse_twin", "fuse_eb")}
            for m in ("mice1", "mice2")
        },
    }
    save("step3_task2.json", out)
    return out


def gate_verdict(t3, t2) -> dict:
    # Best T3 arm vs exp70
    t3_arms = [r for r in t3["table"] if r["arm"] != "exp70_base"]
    best_t3 = max(t3_arms, key=lambda r: (r["delta_vs_exp70"], r["z_glyph"]))
    t2_arms = [r for r in t2["table"] if r["arm"] in ("t2_dead_plus_twin_oof", "t2_dead_plus_eb_shrink")]
    best_t2 = max(t2_arms, key=lambda r: (r["delta_vs_dead"], r["z_vs_dead"]))

    t3_clear = best_t3["delta_vs_exp70"] >= 0.50 and best_t3["z_glyph"] >= 2.5
    t2_clear = best_t2["delta_vs_dead"] >= 0.50 and best_t2["z_vs_dead"] >= 2.5
    t3_iter = 0.20 <= best_t3["delta_vs_exp70"] < 0.50
    t2_iter = 0.20 <= best_t2["delta_vs_dead"] < 0.50

    if t3_clear or t2_clear:
        verdict = "SCALE_T2T3_GPU"
    elif t3_iter or t2_iter:
        verdict = "ITERATE"
    else:
        verdict = "PIVOT_TO_DECODER_EXP92B"

    return {
        "verdict": verdict,
        "best_t3": best_t3,
        "best_t2": best_t2,
        "t3_clear": t3_clear,
        "t2_clear": t2_clear,
        "ALLOW_KAGGLE_SUBMIT": False,
    }


def print_report(health, t3, t2, gate):
    print("\n" + "=" * 88)
    print("EXP92A — Shared 5-Fold Glyph-OOF JointTwinV4 Health")
    print("=" * 88)
    ur = health["OOF_unit_r"]
    rt = health["OOF_retrieve"]
    rs = health["rel_oof_stats"]
    print(
        f"wall_s={health['wall_s']:.0f}  OOF unit r m1={ur['mice1']:.4f} m2={ur['mice2']:.4f}"
    )
    print(
        f"OOF Top-1 m1={rt['mice1']['top1']*100:.2f}% m2={rt['mice2']['top1']*100:.2f}%  "
        f"R@100 m1={rt['mice1']['r_at_100']*100:.2f}% m2={rt['mice2']['r_at_100']*100:.2f}%"
    )
    print(
        f"rel_oof m1 min/med/max={rs['mice1']['min']:.3f}/{rs['mice1']['med']:.3f}/{rs['mice1']['max']:.3f}  "
        f"m2={rs['mice2']['min']:.3f}/{rs['mice2']['med']:.3f}/{rs['mice2']['max']:.3f}"
    )
    print(f"zero_leakage={health['zero_leakage']}")

    print("\n" + "=" * 88)
    print("Task 3 Fold-0")
    print("=" * 88)
    print(
        f"{'arm':22} {'m1':>7} {'m2':>7} {'mean':>7} {'Δ70':>8} {'z':>7} {'top1':>7} {'R@100':>7}  alpha"
    )
    for r in t3["table"]:
        print(
            f"{r['arm']:22} {r['m1_ocf']:7.3f} {r['m2_ocf']:7.3f} {r['mean_ocf']:7.3f} "
            f"{r['delta_vs_exp70']:+8.3f} {r['z_glyph']:7.2f} {r['top1']:7.4f} {r['R@100']:7.4f}  "
            f"{r['inner_picked_alpha']}"
        )

    print("\n" + "=" * 88)
    print("Task 2 Fold-0")
    print("=" * 88)
    print(
        f"{'arm':24} {'m1':>7} {'m2':>7} {'mean':>7} {'Δ76':>8} {'Δdead':>8} {'z_d':>7} "
        f"{'top1':>7} {'R@100':>7} {'gain':>6}  alpha"
    )
    for r in t2["table"]:
        g = f"{r['med_gain']:.3f}" if r.get("med_gain") is not None else "  n/a"
        print(
            f"{r['arm']:24} {r['m1_ocf']:7.3f} {r['m2_ocf']:7.3f} {r['mean_ocf']:7.3f} "
            f"{r['delta_vs_exp76']:+8.3f} {r['delta_vs_dead']:+8.3f} {r['z_vs_dead']:7.2f} "
            f"{r['top1']:7.4f} {r['R@100']:7.4f} {g:>6}  {r['inner_picked_alpha']}"
        )

    print("\n" + "=" * 88)
    print(f"GPU SCALE-UP VERDICT: {gate['verdict']}")
    print(
        f"  best_t3={gate['best_t3']['arm']} Δ={gate['best_t3']['delta_vs_exp70']:+.3f} "
        f"z={gate['best_t3']['z_glyph']:.2f}"
    )
    print(
        f"  best_t2={gate['best_t2']['arm']} Δ_vs_dead={gate['best_t2']['delta_vs_dead']:+.3f} "
        f"z={gate['best_t2']['z_vs_dead']:.2f}"
    )
    print("STOP — ALLOW_KAGGLE_SUBMIT = False")
    print("=" * 88)


def main():
    t_all = time.time()
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    device = device_prefer()
    log(f"device={device}")

    ctx = step1_train_oof(device)
    t3 = step2_task3(ctx)
    t2 = step3_task2(ctx)
    gate = gate_verdict(t3, t2)
    report = {
        "experiment": "EXP92A_OOF_T2T3",
        "ALLOW_KAGGLE_SUBMIT": False,
        "device": str(device),
        "elapsed_sec": time.time() - t_all,
        "oof_health": ctx["health"],
        "task3": t3,
        "task2": t2,
        "gate": gate,
        "tag_note": "Task2 dead_p0.25 / target-day gain calibration = TRANSDUCTIVE",
    }
    save("REPORT_exp92a.json", report)
    print_report(ctx["health"], t3, t2, gate)
    log(f"done in {(time.time()-t_all)/60:.1f} min")


if __name__ == "__main__":
    main()
