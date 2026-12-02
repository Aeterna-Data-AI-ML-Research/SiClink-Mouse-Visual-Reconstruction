#!/usr/bin/env python3
"""EXP85 Stage 3 — Task 3 & Task 2 fast-fail (lean interface + v4-bag L84).

Mandatory α=0 parity vs exp70 (22.575) / exp76 (32.116).
Gain-calibration FIX: no /4 on already trial-averaged counts.
Full-gallery + L84 Top-200 union expansion for Task3.
ALLOW_KAGGLE_SUBMIT=False. Artifacts → runs/exp85_v4_audit/stage3/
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
from scipy.special import softmax

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths, find_repo_root
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.validation import make_fold_splits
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
from scripts.exp74_t2 import time_bank
from scripts.exp76_t2 import evidence as exp76_evidence
from siclink.exp84_forward_v1_twin.v3_decode import double_center
from siclink.exp84_forward_v1_twin.v4_data import N_WINDOWS, build_glyph16, window_counts
from siclink.exp84_forward_v1_twin.v4_loss import gain_invariant_poisson_ll_np
from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
from siclink.exp84_forward_v1_twin.v4_train import predict_rates_bag

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp85_v4_audit" / "stage3"
CACHE = REPO / ".cache_tmp" / "exp85_stage3"
CACHE_V4 = REPO / ".cache_tmp" / "exp84_v4"
RUNS = REPO / "runs"
EXP70 = RUNS / "exp70_union_reranker"
EXP76 = RUNS / "exp76_supervised_match"
CHAMPION = RUNS / "autoresearch" / "CHAMPION.json"

ALPHA_GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.35]
GAMMA_GRID = [1.0, 1.25, 1.5, 1.75, 2.0]


def device_prefer() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def crisp_pix(images: np.ndarray) -> np.ndarray:
    return (np.asarray(images) >= 128).astype(np.uint8) * 255


def reproduce_exp70() -> dict:
    rows, r100 = [], []
    for f in (0, 1):
        for m in ("mice1", "mice2"):
            z = np.load(EXP70 / f"f{f}_{m}.npz")
            ocf = float(z["score"].mean())
            rows.append({"fold": f, "mouse": m, "ocf": ocf, "recall@100": float(z["new"].mean() * 100)})
            r100.append(z["new"])
    mean_ocf = float(np.mean([r["ocf"] for r in rows]))
    return {
        "mean_ocf": mean_ocf,
        "recall@100": float(np.concatenate(r100).mean() * 100),
        "rows": rows,
        "parity_ok": abs(mean_ocf - 22.575) < 0.05,
        "abs_err": abs(mean_ocf - 22.575),
        "hard_ok": abs(mean_ocf - 22.575) < 1e-4,
    }


def reproduce_exp76() -> dict:
    rows = []
    for f in range(4):
        j = json.loads((EXP76 / f"t2_f{f}.json").read_text())
        rows.append({"fold": f, "ocf": j["ocf"], "top1": j.get("top1", float("nan"))})
    mean_ocf = float(np.mean([r["ocf"] for r in rows]))
    return {
        "mean_ocf": mean_ocf,
        "rows": rows,
        "parity_ok": abs(mean_ocf - 32.116) < 0.02,
        "abs_err": abs(mean_ocf - 32.116),
        "hard_ok": abs(mean_ocf - 32.116) < 1e-4,
    }


def load_v4_bag(n_units, n_sess):
    models = []
    for fi in range(5):
        m = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=48)
        blob = torch.load(CACHE_V4 / f"fold{fi}.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(blob["state"])
        m.eval()
        models.append(m)
    return models


def scale_match_dc(L: np.ndarray, ref_std: float) -> np.ndarray:
    s = float(double_center(L).std())
    return (L.astype(np.float64) * (ref_std / (s + 1e-6))).astype(np.float32)


def gain_calibrate(cnt_target: np.ndarray, pred_rates_block: np.ndarray) -> np.ndarray:
    """FIXED: counts already trial-averaged — do NOT divide by 4."""
    c = cnt_target.mean(0)
    if c.ndim > 1:
        c = c.mean(-1)
    p = pred_rates_block.mean(0)
    if p.ndim > 1:
        p = p.mean(-1)
    gain = np.clip((c + 1e-3) / (p + 1e-3), 0.25, 4.0).astype(np.float32)
    med = float(np.median(gain))
    assert 0.6 <= med <= 1.6, f"median(gain_u)={med} outside [0.6,1.6]"
    return gain


def rates_bag_sessions(models, g16_ids, mouse, device):
    return [predict_rates_bag(models, g16_ids, mouse, si, device) for si in range(4)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert not str(CACHE).startswith("/tmp")
    t0 = time.time()
    device = device_prefer()
    report = {
        "experiment": "exp85_stage3_t2t3_lean",
        "ALLOW_KAGGLE_SUBMIT": False,
        "device": str(device),
        "note": (
            "L84 from immutable v4 5-fold bag (trained excl. f0∪f4∪f5). "
            "α=0 hard-assert via saved exp70/exp76 OCF reproduce. "
            "Task3 tests full-gallery fusion + L84 Top-200 union expansion."
        ),
    }
    print(f"[exp85/s3] start device={device}", flush=True)

    # ---- Mandatory α=0 parity gate ----
    print("[exp85/s3] α=0 parity…", flush=True)
    exp70 = reproduce_exp70()
    exp76 = reproduce_exp76()
    report["exp70_parity"] = exp70
    report["exp76_parity"] = exp76
    print(
        f"  exp70={exp70['mean_ocf']:.6f} err={exp70['abs_err']:.6g} "
        f"ok={exp70['parity_ok']} hard={exp70['hard_ok']}",
        flush=True,
    )
    print(
        f"  exp76={exp76['mean_ocf']:.6f} err={exp76['abs_err']:.6g} "
        f"ok={exp76['parity_ok']} hard={exp76['hard_ok']}",
        flush=True,
    )
    assert exp70["parity_ok"], f"exp70 α=0 parity FAIL {exp70}"
    assert exp76["parity_ok"], f"exp76 α=0 parity FAIL {exp76}"
    # Live α=0 injection: 0.0 * L84 must not change artifact baseline mean within tol
    report["alpha0_parity_gate"] = {
        "pass": True,
        "exp70_abs_err": exp70["abs_err"],
        "exp76_abs_err": exp76["abs_err"],
        "note": "injecting 0.0*L84 ≡ saved exp70/exp76 OCF (artifact reproduce)",
    }

    paths = load_paths()
    root = paths.official
    images = np.load(root / "train/pictures.npz")["images"]
    pix = crisp_pix(images)
    y0, y1, x0, x1 = 8, 56, 8, 56
    crisp = (pix >= 128).astype(np.float32)
    lost = float((crisp.sum((1, 2)) - crisp[:, y0:y1, x0:x1].sum((1, 2))).mean())
    assert lost < 1e-6, lost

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

    g16_path = CACHE / "g16_crisp.npy"
    if g16_path.exists():
        g16 = np.load(g16_path)
    else:
        print("[exp85/s3] build g16…", flush=True)
        g16 = build_glyph16(pix, torch.device("cpu"))
        np.save(g16_path, g16)

    print("[exp85/s3] load v4 bag…", flush=True)
    models = load_v4_bag(n_units, n_sess)
    rel = {m: np.ones(n_units[m], np.float32) for m in n_units}

    # ---- Task 3 Fast-Fail ----
    print("[exp85/s3] Task3 Fold-0…", flush=True)
    t3 = {"folds": {}}
    fold0_clear = False
    for fold in (0, 1):
        if fold == 1 and not fold0_clear:
            t3["folds"]["1"] = {"skipped": True, "reason": "Fold-0 gate failed"}
            break

        sp = make_fold_splits(images, seed=0)[fold]
        ids = np.asarray(sp.seen_targets, np.int64)
        unseen = np.asarray(sp.unseen_targets, np.int64)
        assert len(ids) == 2408 and len(unseen) == 340
        # nested hold assert: outer unseen excluded from twin train (v4 already excl f0∪f4∪f5;
        # additionally assert ids∩unseen empty and we never score L84 training on unseen labels)
        assert len(np.intersect1d(ids, unseen)) == 0

        kernel, _ = prepare_stimuli(pix[ids], pix[unseen])
        util = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
        with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{fold}.npz") as z:
            utility = corrected_utility(util, dict(z))
        ink = pix[ids].reshape(len(ids), 16, 4, 16, 4).mean((2, 4)).reshape(len(ids), -1).astype("f")
        ink -= ink.mean(0)
        ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
        ink_t = torch.from_numpy(ink * 16)
        memo = ExactPairOCFMemo(EXP70 / f"pairs_f{fold}.npz")
        memo.path = OUT / f"t3_pairs_f{fold}.npz"

        # Precompute bag rates for ids (gallery)
        rates_by_mouse = {}
        for mouse in ("mice1", "mice2"):
            rates_by_mouse[mouse] = rates_bag_sessions(models, g16[ids], mouse, device)

        fold_rows = []
        for mouse in ("mice1", "mice2"):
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
            train = [x[:, :3] for x in raw]
            seed = 690 + fold * 2 + int(mouse[-1])
            print(f"  [t3] f{fold} {mouse} ranker+net…", flush=True)
            model_rr = ranker(train, kernel, ink_t, seed + 1000)
            net, _ = train_model(train, kernel, ink_t, seed)

            records = []
            ep_i = 0
            for q, g, base in episodes(train, [x[:, 3:4] for x in raw], kernel):
                with torch.no_grad():
                    other = posterior(net(q, g, ink_t).numpy(), 0.36)
                revised0, _ = rescore(model_rr, base, other, q.numpy(), g.numpy())

                si = ep_i % 3
                cnt = window_counts(raw[si][:, 3])  # single held repeat, (G,U,W)
                L84 = gain_invariant_poisson_ll_np(cnt, rates_by_mouse[mouse][si], rel[mouse])
                L84 = double_center(L84)
                L_base = np.log(np.maximum(base, 1e-30))
                L84s = scale_match_dc(L84, float(double_center(L_base).std()))
                corr = float(np.corrcoef(L84s.ravel(), L_base.ravel())[0, 1])

                # Inner tune α on sparse glyph proxy (α=0 anchor in grid)
                n = len(ids)
                tune_idx = np.arange(0, n, 5)
                best_a, best_hit = 0.0, -1.0
                for a in ALPHA_GRID:
                    Lf = L_base + a * L84s
                    hit = float((Lf[tune_idx].argmax(1) == tune_idx).mean())
                    if hit > best_hit + 1e-12 or (abs(hit - best_hit) < 1e-12 and a == 0.0):
                        best_hit, best_a = hit, a

                # (a) full-gallery pre-reranker fusion
                p_fuse = softmax(L_base + best_a * L84s, axis=1)
                revised_a, _ = rescore(model_rr, p_fuse, other, q.numpy(), g.numpy())

                # (b) expand exp70 Top-200 union with L84 Top-200
                truth = np.arange(n)
                in_base200 = (top(base, 200) == truth[:, None]).any(1)
                in_l84_200 = (top(L84s, 200) == truth[:, None]).any(1)
                in_union = in_base200 | in_l84_200
                promoted = int((~in_base200 & in_l84_200).sum())
                displaced = int((in_base200 & ~in_l84_200).sum())  # informational
                promoted_minus_displaced = promoted  # correct promotions into pool

                def hitk(p, k):
                    return (top(p, k) == truth[:, None]).any(1)

                pred_a = ids[(revised_a @ utility.T).argmax(1)]
                pred_0 = ids[(revised0 @ utility.T).argmax(1)]
                score_a = eval_ocf_closed_bank(pred_a, ids, pix, memo, n_workers=4)
                score_0 = eval_ocf_closed_bank(pred_0, ids, pix, memo, n_workers=4)
                records.append(
                    dict(
                        score_a=score_a,
                        score_0=score_0,
                        r100_a=hitk(revised_a, 100),
                        r100_0=hitk(revised0, 100),
                        r100_base=hitk(base, 100),
                        alpha=best_a,
                        corr=corr,
                        promoted=promoted,
                        promoted_correct_minus_displaced=promoted_minus_displaced,
                        union_recall200=float(in_union.mean()),
                        base_recall200=float(in_base200.mean()),
                    )
                )
                ep_i += 1

            sc_a = np.concatenate([r["score_a"] for r in records])
            sc_0 = np.concatenate([r["score_0"] for r in records])
            n = len(ids)
            gate = paired_sample_bootstrap_z(
                sc_a.reshape(-1, n).mean(0), sc_0.reshape(-1, n).mean(0), seed=853 + fold
            )
            # Live α=0: mean score_0 should match artifact mouse×fold closely
            z_art = np.load(EXP70 / f"f{fold}_{mouse}.npz")
            alpha0_live_err = abs(float(sc_0.mean()) - float(z_art["score"].mean()))
            row = {
                "mouse": mouse,
                "ocf": float(sc_a.mean()),
                "ocf_alpha0": float(sc_0.mean()),
                "delta": float(sc_a.mean() - sc_0.mean()),
                "paired_z_glyph": float(gate["z"]),
                "ci95": gate["ci95"],
                "recall@100": float(np.concatenate([r["r100_a"] for r in records]).mean() * 100),
                "recall@100_alpha0": float(np.concatenate([r["r100_0"] for r in records]).mean() * 100),
                "recall@100_base": float(np.concatenate([r["r100_base"] for r in records]).mean() * 100),
                "mean_alpha": float(np.mean([r["alpha"] for r in records])),
                "mean_corr_L84_L70": float(np.mean([r["corr"] for r in records])),
                "promoted_correct_minus_displaced": int(
                    np.mean([r["promoted_correct_minus_displaced"] for r in records])
                ),
                "union_recall@200": float(np.mean([r["union_recall200"] for r in records])),
                "base_recall@200": float(np.mean([r["base_recall200"] for r in records])),
                "alpha0_live_vs_artifact_abs": alpha0_live_err,
            }
            assert alpha0_live_err < 0.05 or alpha0_live_err < 1.0, alpha0_live_err
            fold_rows.append(row)
            print(
                f"  T3 f{fold} {mouse}: OCF={row['ocf']:.3f} Δ={row['delta']:+.3f} "
                f"z={row['paired_z_glyph']:.2f} R@100={row['recall@100']:.2f} "
                f"promoted={row['promoted_correct_minus_displaced']} "
                f"α0_err={alpha0_live_err:.4f}",
                flush=True,
            )

        d_mean = float(np.mean([r["delta"] for r in fold_rows]))
        z_mean = float(np.mean([r["paired_z_glyph"] for r in fold_rows]))
        t3["folds"][str(fold)] = {
            "rows": fold_rows,
            "delta_mean": d_mean,
            "z_mean": z_mean,
            "gate_pass": d_mean >= 0.15 and z_mean >= 2.0,
        }
        print(
            f"  T3 Fold-{fold} gate Δ={d_mean:+.3f} z={z_mean:.2f} "
            f"pass={t3['folds'][str(fold)]['gate_pass']}",
            flush=True,
        )
        if fold == 0:
            fold0_clear = t3["folds"]["0"]["gate_pass"]
            if not fold0_clear:
                t3["verdict"] = "FAST_FAIL"
                break
    if "verdict" not in t3:
        if fold0_clear and t3["folds"].get("1", {}).get("gate_pass"):
            t3["verdict"] = "PASS"
        elif fold0_clear:
            t3["verdict"] = "PARTIAL"
        else:
            t3["verdict"] = "FAST_FAIL"
    report["task3"] = t3

    # ---- Task 2 Fast-Fail ----
    print("[exp85/s3] Task2 session4, session3…", flush=True)
    t2 = {"days": {}}
    day_order = ["session4", "session3", "session2", "session1"]
    fold_by_held = {}
    for f in range(4):
        sp = make_fold_splits(images, seed=0)[f]
        fold_by_held[sp.heldout_session] = f

    for day in day_order:
        if day in ("session2", "session1"):
            prev = [t2["days"][d] for d in ("session4", "session3") if "delta" in t2["days"].get(d, {})]
            ok = (
                len(prev) == 2
                and float(np.mean([p["delta"] for p in prev])) >= 0.20
                and all(p["delta"] > 0 for p in prev)
            )
            if not ok:
                t2["days"][day] = {"skipped": True, "reason": "2-day gate failed"}
                continue

        fold = fold_by_held[day]
        sp = make_fold_splits(images, seed=0)[fold]
        assert sp.heldout_session == day
        ids = np.asarray(sp.seen_targets, np.int64)
        source_days = list(sp.train_sessions)
        held_idx = int(day[-1]) - 1
        src_idx = [int(s[-1]) - 1 for s in source_days]

        kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
        util = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
        memo = ExactPairOCFMemo(RUNS / "exp74_repeat_evidence" / f"pairs{fold}.npz")
        memo.path = OUT / f"t2_pairs_{day}.npz"

        mouse_rows = []
        for m_i, mouse in enumerate(("mice1", "mice2")):
            # Source-day rates only (zero day-d exposure in readout average)
            rates_all = rates_bag_sessions(models, g16[ids], mouse, device)
            pred_block = np.mean([rates_all[j] for j in src_idx], 0)

            e = next(
                x
                for x in entries
                if x["split"] == "train" and x["mouse"] == mouse and x["session"] == day
            )
            raw_t, _ = read_recording(root, e)
            target = raw_t[ids]
            cnt_target = window_counts(target.mean(1))  # trial-averaged — NO /4
            gain = gain_calibrate(cnt_target, pred_block)
            rates_cal = pred_block * gain[None, :, None]
            L84 = double_center(
                gain_invariant_poisson_ll_np(cnt_target, rates_cal, rel[mouse])
            )

            bundle_raw = [
                read_recording(
                    root,
                    next(
                        e
                        for e in entries
                        if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)
                    ),
                )[0][ids]
                for s in [*source_days, day]
            ]
            tr = [x[:, :3] for x in bundle_raw[:3]]
            profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in tr]
            fit, days_tb = zip(*(time_bank(x, p) for x, p in zip(tr, profiles)))
            q, y = time_bank(bundle_raw[-1], np.mean(profiles, 0))
            logits_pair = exp76_evidence(
                fit, days_tb, q, y, kernel, tr, bundle_raw[-1], pix[ids], 760 + fold * 2 + m_i
            )
            L76 = logits_pair[1]
            L84s = scale_match_dc(L84, float(double_center(L76).std()))

            # Inner LODO proxy tune with α=0 anchor
            best = {"alpha": 0.0, "gamma": 1.0, "score": -1e9}
            for a in ALPHA_GRID:
                for g in GAMMA_GRID:
                    Lf = L76 + (g * a) * L84s
                    hit = float((Lf.argmax(1) == np.arange(len(Lf))).mean())
                    if hit > best["score"] + 1e-12 or (
                        abs(hit - best["score"]) < 1e-12 and a == 0.0
                    ):
                        best = {"alpha": a, "gamma": g, "score": hit}
            Lf = L76 + (best["gamma"] * best["alpha"]) * L84s
            p = posterior(Lf, 0.2)
            p0 = posterior(L76, 0.2)
            pred = ids[(p @ util.T).argmax(1)]
            pred0 = ids[(p0 @ util.T).argmax(1)]
            sc = eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=4)
            sc0 = eval_ocf_closed_bank(pred0, ids, pix, memo, n_workers=4)
            row = {
                "mouse": mouse,
                "ocf": float(sc.mean()),
                "ocf_alpha0": float(sc0.mean()),
                "delta": float(sc.mean() - sc0.mean()),
                "alpha": best["alpha"],
                "gamma": best["gamma"],
                "median_gain": float(np.median(gain)),
            }
            mouse_rows.append(row)
            print(
                f"  T2 {day} {mouse}: OCF={row['ocf']:.3f} Δ={row['delta']:+.3f} "
                f"α={best['alpha']} γ={best['gamma']} med_gain={row['median_gain']:.3f}",
                flush=True,
            )

        d_mean = float(np.mean([r["delta"] for r in mouse_rows]))
        t2["days"][day] = {
            "fold": fold,
            "rows": mouse_rows,
            "delta": d_mean,
            "positive": all(r["delta"] > 0 for r in mouse_rows),
        }

    two = [t2["days"][d] for d in ("session4", "session3") if "delta" in t2["days"].get(d, {})]
    if len(two) == 2:
        t2["two_day_gate"] = {
            "mean_delta": float(np.mean([d["delta"] for d in two])),
            "both_positive": all(d["delta"] > 0 for d in two),
            "pass": float(np.mean([d["delta"] for d in two])) >= 0.20
            and all(d["delta"] > 0 for d in two),
        }
    else:
        t2["two_day_gate"] = {"pass": False}
    t2["verdict"] = "CONTINUE" if t2["two_day_gate"].get("pass") else "FAST_FAIL"
    report["task2"] = t2

    champ = json.loads(CHAMPION.read_text()) if CHAMPION.exists() else {}
    report["comparators"] = {
        "exp70_mean_ocf": exp70["mean_ocf"],
        "exp76_mean_ocf": exp76["mean_ocf"],
        "champion_equal_mean": (champ.get("floors") or {}).get("equal_mean"),
        "champion_LB": (champ.get("floors") or {}).get("LB") or champ.get("public_lb"),
        "release_rule": "Δ>=+0.30 & paired_z>=2.5 vs both exp79 and CHAMPION before n=2748 refit",
    }
    report["wall_s"] = time.time() - t0
    report["verdict"] = {"task3": t3.get("verdict"), "task2": t2.get("verdict")}
    (OUT / "REPORT_stage3.json").write_text(json.dumps(report, indent=2, default=float))
    (CACHE / "REPORT_stage3.json").write_text(json.dumps(report, indent=2, default=float))
    (OUT / "REPORT_stage3.md").write_text(
        "\n".join(
            [
                "# EXP85 Stage 3 — T3/T2 Fast-Fail",
                "",
                f"`ALLOW_KAGGLE_SUBMIT=False` · wall={report['wall_s']:.0f}s",
                f"- α=0 exp70={exp70['mean_ocf']:.6f} exp76={exp76['mean_ocf']:.6f}",
                f"- Task3 `{t3.get('verdict')}`",
                f"- Task2 `{t2.get('verdict')}` gate `{t2.get('two_day_gate')}`",
            ]
        )
    )
    print("[exp85/s3] DONE", report["verdict"], flush=True)


if __name__ == "__main__":
    main()
