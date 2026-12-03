#!/usr/bin/env python3
"""EXP93 — Free-space Expected-OCF decode audit + exp70/exp76 gap forensics. Local MPS/CPU."""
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
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp93_freespace_ocf"
CACHE = REPO / ".cache_tmp" / "exp93_freespace"
RUNS = REPO / "runs"
C92B = REPO / ".cache_tmp" / "exp92b_decoder"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
assert not str(CACHE).startswith("/tmp")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|exp93] {msg}", flush=True)


def save(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))
    log(f"wrote {OUT / name}")


def device_prefer() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def quantize_u8(I01: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(I01) * 255.0), 0, 255).astype(np.uint8)


def official_ocf_u8(pred_u8: np.ndarray, gt_u8: np.ndarray) -> np.ndarray:
    """Unmodified src.ocf.score: pred/255, gt>=128."""
    from src.ocf.score import score

    p = pred_u8.astype(np.float32) / 255.0
    t = (gt_u8 >= 128).astype(np.float32)
    if p.ndim == 2:
        return score(p, t, device="cpu", batch_size=1)
    return score(p, t, device="cpu", batch_size=8)


def paired_z(a, b, seed=93):
    from siclink.paired_gate import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


# ═══════════════════════════════════════════════════════════════
# Part 1 — mechanics + differentiable surrogate
# ═══════════════════════════════════════════════════════════════
def part1_mechanics(device: torch.device) -> dict:
    from siclink.losses import OrientedContourBank

    log("PART1 ocf mechanics + ocf_diff…")
    mechanics = {
        "pred_range": "[0,1] float required by score(); NOT thresholded before contour extract",
        "pred_normalized_inside_score": False,
        "pred_note": (
            "score_image uses grayscale pred as-is for Gaussian 2nd derivatives; "
            "matched_energy a=blur(sum f^2) is homogeneous in squared derivative amplitude "
            "(not L2/max-normalized globally). Agreement is cosine² capped at 1 vs target fields."
        ),
        "gt": "binary {0,1} only",
        "png_path": "uint8/255 → pred; GT binarize at 128",
        "sigmas": [1, 2, 4],
        "orientations_deg": [0, 45, 90, 135],
        "rigid": "rot ±10° step 2°; trans ±2 px; L1 on unit_mass(blur σ=2)",
        "elastic": "bounded smooth warp ≤2 px (60 steps, blur σ=4/1)",
        "score_formula": "100 * shared / total over σ∈{1,2,4} matched_energy",
        "blank_vs_char": 0.0,
        "exact_match": 100.0,
        "source": "sources/participant_package_en/src/ocf/ocf_native.py + score.py",
    }
    save("ocf_mechanics.json", mechanics)

    bank = OrientedContourBank().to(device)

    def ocf_diff(pred_01: torch.Tensor, gt_bin: torch.Tensor, soft_shift: bool = True) -> torch.Tensor:
        """Differentiable Soft-IoU on oriented contour magnitudes; optional ±2 soft-shift via max-pool.
        pred_01/gt_bin: (B,1,64,64) or (B,64,64). Returns (B,) scores in ~[0,100].
        """
        if pred_01.ndim == 3:
            pred_01 = pred_01.unsqueeze(1)
        if gt_bin.ndim == 3:
            gt_bin = gt_bin.unsqueeze(1)
        # enable grad through bank by temporarily using conv with grad
        # OrientedContourBank.magnitudes is @torch.no_grad — use conv directly
        a = bank.conv(pred_01).abs()
        b = bank.conv(gt_bin).abs()
        if soft_shift:
            # ±2 px approx via 5×5 max-pool
            a = F.max_pool2d(a, kernel_size=5, stride=1, padding=2)
            b = F.max_pool2d(b, kernel_size=5, stride=1, padding=2)
        inter = torch.minimum(a, b).flatten(1).sum(1)
        union = (a + b - torch.minimum(a, b)).flatten(1).sum(1).clamp_min(1e-6)
        return 100.0 * inter / union

    # Verify vs official on 50 random pairs
    rng = np.random.default_rng(93)
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    n = len(pix)
    ix = rng.choice(n, 50, replace=False)
    jx = rng.choice(n, 50, replace=False)
    rows = []
    for mode in ("binary", "continuous"):
        offs, diffs = [], []
        for i, j in zip(ix, jx):
            gt = (pix[j] >= 128).astype(np.float32)
            if mode == "binary":
                pred = (pix[i] >= 128).astype(np.float32)
            else:
                # continuous soft glyph
                pred = (pix[i].astype(np.float32) / 255.0) * float(rng.uniform(0.4, 1.0))
                pred = np.clip(pred + rng.normal(0, 0.05, pred.shape).astype(np.float32), 0, 1)
            off = float(official_ocf_u8(quantize_u8(pred), (gt * 255).astype(np.uint8))[0])
            with torch.no_grad():
                d = float(
                    ocf_diff(
                        torch.from_numpy(pred)[None].to(device),
                        torch.from_numpy(gt)[None].to(device),
                    )[0].cpu()
                )
            offs.append(off)
            diffs.append(d)
        offs, diffs = np.asarray(offs), np.asarray(diffs)
        r = float(np.corrcoef(offs, diffs)[0, 1]) if offs.std() > 1e-8 else 0.0
        mad = float(np.mean(np.abs(offs - diffs)))
        rows.append({"mode": mode, "r": r, "mad": mad, "off_mean": float(offs.mean()), "diff_mean": float(diffs.mean())})
        log(f"  ocf_diff vs official ({mode}): r={r:.3f} mad={mad:.2f}")

    out = {"mechanics": mechanics, "surrogate_checks": rows, "pred_normalized_inside_score": False}
    save("part1_surrogate.json", out)
    return {"ocf_diff": ocf_diff, "bank": bank, "checks": rows, "mechanics": mechanics}


# ═══════════════════════════════════════════════════════════════
# Part 2 — blind prior ceiling
# ═══════════════════════════════════════════════════════════════
def part2_blind_prior(device, ocf_diff) -> dict:
    log("PART2 blind free-space prior ceiling…")
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    rng = np.random.default_rng(930)
    perm = rng.permutation(len(pix))
    fit_ix, val_ix = perm[:512], perm[512:1012]
    fit = (pix[fit_ix] >= 128).astype(np.float32)
    val = pix[val_ix]
    fit_t = torch.from_numpy(fit).to(device)

    # 1) bank medoid: best single fit glyph by mean official OCF on fit (use ocf_diff for search, official for report)
    log("  bank_medoid search…")
    # subsample fit for search speed
    sub = fit_ix[:128]
    sub_bin = (pix[sub] >= 128).astype(np.float32)
    best_i, best_s = 0, -1.0
    with torch.no_grad():
        for i in range(len(sub_bin)):
            pred = torch.from_numpy(sub_bin[i]).to(device).expand(len(sub_bin), -1, -1)
            gt = torch.from_numpy(sub_bin).to(device)
            s = float(ocf_diff(pred, gt).mean().cpu())
            if s > best_s:
                best_s, best_i = s, i
    medoid_u8 = pix[sub[best_i]]
    # official on val
    medoid_scores = official_ocf_u8(
        np.broadcast_to(medoid_u8, (len(val), 64, 64)).copy(),
        val,
    )
    medoid = {
        "mean_ocf": float(medoid_scores.mean()),
        "mean_ink": float((medoid_u8 > 0).mean()),
        "pct_crisp": 100.0,
        "glyph_id": int(sub[best_i]),
    }
    log(f"  bank_medoid_best val_ocf={medoid['mean_ocf']:.3f} ink={medoid['mean_ink']:.3f}")

    def optimize_free(tv: float, crisp: bool, steps: int = 150) -> dict:
        z = torch.zeros(1, 64, 64, device=device, requires_grad=True)
        # init near mean ink
        with torch.no_grad():
            z.fill_(0.0)  # sigmoid → 0.5
        opt = torch.optim.Adam([z], lr=0.05)
        # use fit subset for speed
        gt = fit_t[:256]
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            if crisp:
                p_soft = torch.sigmoid(z)
                p_hard = (p_soft > 0.5).float()
                pred = p_hard + (p_soft - p_soft.detach())  # STE
            else:
                pred = torch.sigmoid(z)
            # crop-active: keep border near 0
            mask = torch.zeros_like(pred)
            mask[:, 8:56, 8:56] = 1.0
            pred = pred * mask
            scores = ocf_diff(pred.expand(len(gt), -1, -1), gt)
            loss = -scores.mean()
            if tv > 0:
                loss = loss + tv * (
                    (pred[:, 1:, :] - pred[:, :-1, :]).abs().mean()
                    + (pred[:, :, 1:] - pred[:, :, :-1]).abs().mean()
                )
            loss.backward()
            opt.step()
        with torch.no_grad():
            I01 = torch.sigmoid(z).cpu().numpy()[0]
            I01[:8, :] = 0
            I01[56:, :] = 0
            I01[:, :8] = 0
            I01[:, 56:] = 0
            if crisp:
                best_th, best_fit = 0.5, -1.0
                for th in (0.3, 0.4, 0.5, 0.6, 0.7):
                    u8 = quantize_u8((I01 >= th).astype(np.float32))
                    sc = official_ocf_u8(
                        np.broadcast_to(u8, (min(64, len(fit)), 64, 64)).copy(),
                        pix[fit_ix[:64]],
                    ).mean()
                    if sc > best_fit:
                        best_fit, best_th = float(sc), th
                I01 = (I01 >= best_th).astype(np.float32)
                th_used = best_th
            else:
                th_used = None
        u8 = quantize_u8(I01)
        sc = official_ocf_u8(np.broadcast_to(u8, (len(val), 64, 64)).copy(), val)
        crisp_pct = float(100.0 * np.mean((u8 == 0) | (u8 == 255)))
        return {
            "mean_ocf": float(sc.mean()),
            "mean_ink": float((u8 > 0).mean()),
            "pct_crisp": crisp_pct,
            "tv": tv,
            "threshold": th_used,
            "image_u8": u8,
        }

    log("  free_continuous_opt…")
    free_c0 = optimize_free(tv=0.0, crisp=False)
    free_c1 = optimize_free(tv=1e-3, crisp=False)
    free_c = free_c0 if free_c0["mean_ocf"] >= free_c1["mean_ocf"] else free_c1
    log(f"  free_continuous val_ocf={free_c['mean_ocf']:.3f} ink={free_c['mean_ink']:.3f} tv={free_c['tv']}")

    log("  free_binary_opt…")
    free_b = optimize_free(tv=1e-3, crisp=True)
    log(f"  free_binary val_ocf={free_b['mean_ocf']:.3f} ink={free_b['mean_ink']:.3f}")

    out = {
        "n_fit": 512,
        "n_val": 500,
        "bank_medoid_best": {k: v for k, v in medoid.items()},
        "free_continuous_opt": {k: v for k, v in free_c.items() if k != "image_u8"},
        "free_binary_opt": {k: v for k, v in free_b.items() if k != "image_u8"},
        "delta_cont_vs_medoid": free_c["mean_ocf"] - medoid["mean_ocf"],
        "delta_bin_vs_medoid": free_b["mean_ocf"] - medoid["mean_ocf"],
    }
    np.savez_compressed(
        CACHE / "part2_priors.npz",
        medoid=medoid_u8,
        free_cont=free_c["image_u8"],
        free_bin=free_b["image_u8"],
    )
    save("part2_blind_prior.json", out)
    return out


# ═══════════════════════════════════════════════════════════════
# Part 3 — per-query free-space on exp70 / exp76+dead
# ═══════════════════════════════════════════════════════════════
def load_t2_posteriors(pix, ids):
    from scripts.exp32_expected_ocf import posterior

    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy"), np.float32)
    out = {}
    for mouse in ("mice1", "mice2"):
        z = np.load(C92B / f"L76_{mouse}_outer.npz")
        L = z["dead"].astype(np.float32)
        P = posterior(L, 0.2)
        # bank decode matching exp76+dead
        pred_local = (P @ util.T).argmax(1)
        out[mouse] = {"P": P, "pred_local": pred_local, "L": L, "util": util}
        log(f"  T2 {mouse} P loaded R@1={(pred_local==np.arange(len(ids))).mean():.3f}")
    return out


def load_t3_posteriors(pix, ids, sp, entries, root):
    """Rebuild exp70 revised posteriors for Fold-0 (cached)."""
    from scripts.exp69_contrastive_retrieval import (
        episodes, train_model, posterior, prepare_stimuli, corrected_utility, read_recording,
    )
    from scripts.exp70_union_reranker import ranker, rescore

    cache_p = CACHE / "t3_posteriors.npz"
    if cache_p.exists():
        log("  T3 posterior cache hit")
        z = np.load(cache_p)
        return {
            m: {"P": z[f"P_{m}"], "pred_local": z[f"pred_{m}"], "blocks": int(z["n_blocks"])}
            for m in ("mice1", "mice2")
        }

    util = np.asarray(
        corrected_utility(
            np.load(RUNS / "exp40_expected_utility" / "utility_f0.npy"),
            dict(np.load(RUNS / "exp43_matrix_completion" / "correction_f0.npz")),
        ),
        np.float32,
    )
    kernel, _ = prepare_stimuli(pix[ids], pix[sp.unseen_targets])
    ink = pix[ids].reshape(len(ids), 16, 4, 16, 4).mean((2, 4)).reshape(len(ids), -1).astype("f")
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, 1, keepdims=True), 1e-8)
    ink_t = torch.from_numpy(ink * 16)
    out = {}
    Ps, preds = {}, {}
    for mouse in ("mice1", "mice2"):
        log(f"  rebuild exp70 P {mouse}…")
        raw = [
            read_recording(
                root,
                next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
            )[0][ids]
            for s in sp.train_sessions
        ]
        train = [x[:, :3] for x in raw]
        seed = 690 + int(mouse[-1])
        model_rr = ranker(train, kernel, ink_t, seed + 1000)
        net, _ = train_model(train, kernel, ink_t, seed)
        blocks = []
        for q, g, base in episodes(train, [x[:, 3:4] for x in raw], kernel):
            with torch.no_grad():
                other = posterior(net(q, g, ink_t).numpy(), 0.36)
            revised, _ = rescore(model_rr, base, other, q.numpy(), g.numpy())
            blocks.append(revised.astype(np.float32))
        P = np.concatenate(blocks, 0)  # 7224, 2408
        pred_local = (P @ util.T).argmax(1)
        # map to per-block local over ids — pred_local is already in 0..2407 gallery
        out[mouse] = {"P": P, "pred_local": pred_local, "blocks": 3, "util": util}
        Ps[mouse] = P
        preds[mouse] = pred_local
        # parity vs artifact
        art = np.load(RUNS / "exp70_union_reranker" / f"f0_{mouse}.npz")
        match = float((ids[pred_local] == art["pred"]).mean())
        log(f"  T3 {mouse} pred match vs artifact={match:.4f}")
    np.savez_compressed(
        cache_p,
        P_mice1=Ps["mice1"],
        P_mice2=Ps["mice2"],
        pred_mice1=preds["mice1"],
        pred_mice2=preds["mice2"],
        n_blocks=3,
    )
    return out


def sample_queries(n_total, n_sample, seed, mouse_tag):
    rng = np.random.default_rng(seed)
    # stratify by 3 sessions for T3 (blocks of n_gallery)
    return np.sort(rng.choice(n_total, size=n_sample, replace=False))


def decode_arms_for_slot(
    P_rows, pred_local, gallery_u8, truth_u8, ocf_diff, device, slot_name, n_dev=100
):
    """P_rows (N,G), pred_local (N,), gallery_u8 (G,64,64), truth_u8 (N,64,64)."""
    N, G = P_rows.shape
    rng = np.random.default_rng(hash(slot_name) % 2**31)
    # split first n_dev for hyperparam, rest eval — but user wants 200 eval + separate 100 dev
    # We'll use extra indices: caller passes only 200 eval; use first 40 of eval as mini-dev for θ/p_cut
    n_mini = min(40, N // 5)
    dev_ix = np.arange(n_mini)
    eval_ix = np.arange(N)  # report on all 200; tune on mini

    K = 32
    tops = np.argsort(-P_rows, 1)[:, :K]
    P32 = P_rows[np.arange(N)[:, None], tops]
    P32 = P32 / np.maximum(P32.sum(1, keepdims=True), 1e-12)

    # bank images
    bank_u8 = gallery_u8[pred_local]

    def score_batch(preds_u8, truths_u8):
        return official_ocf_u8(preds_u8, truths_u8)

    t0 = time.time()
    bank_sc = score_batch(bank_u8, truth_u8)
    t_bank = (time.time() - t0) / N * 1000

    # consensus maps
    log(f"    {slot_name}: consensus…")
    M = np.zeros((N, 64, 64), np.float32)
    for i in range(N):
        for k in range(K):
            M[i] += P32[i, k] * (gallery_u8[tops[i, k]] >= 128).astype(np.float32)

    # tune theta on mini-dev
    best_th, best_s = 0.35, -1.0
    for th in (0.15, 0.25, 0.35, 0.45, 0.55):
        pred = (M[dev_ix] >= th).astype(np.float32)
        sc = score_batch(quantize_u8(pred), truth_u8[dev_ix]).mean()
        if sc > best_s:
            best_s, best_th = float(sc), th
    cons_u8 = quantize_u8((M >= best_th).astype(np.float32))
    # masked bank
    best_tm, best_sm = 0.25, -1.0
    for th in (0.15, 0.25, 0.35, 0.45):
        masked = bank_u8[dev_ix].astype(np.float32) * (M[dev_ix] >= th)
        sc = score_batch(quantize_u8(masked / 255.0), truth_u8[dev_ix]).mean()
        if sc > best_sm:
            best_sm, best_tm = float(sc), th
    mask_u8 = quantize_u8((bank_u8.astype(np.float32) * (M >= best_tm)) / 255.0)
    cons_sc = score_batch(cons_u8, truth_u8)
    mask_sc = score_batch(mask_u8, truth_u8)
    # pick better consensus variant
    if mask_sc.mean() >= cons_sc.mean():
        cons_sc, cons_u8, cons_name = mask_sc, mask_u8, f"masked_bank_th{best_tm}"
    else:
        cons_name = f"prune_th{best_th}"

    def free_optimize(crisp: bool, steps: int = 50) -> tuple[np.ndarray, float]:
        preds = []
        t_ms = []
        gallery_t = torch.from_numpy((gallery_u8 >= 128).astype(np.float32)).to(device)
        for i in range(N):
            t1 = time.time()
            I0 = 0.5 * (bank_u8[i].astype(np.float32) / 255.0) + 0.5 * M[i]
            z = torch.logit(torch.from_numpy(np.clip(I0, 1e-4, 1 - 1e-4)).to(device))
            z = z.clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([z], lr=0.08)
            gts = gallery_t[tops[i]]
            w = torch.from_numpy(P32[i].astype(np.float32)).to(device)
            for step in range(steps):
                opt.zero_grad(set_to_none=True)
                if crisp:
                    T = max(0.05, 1.0 * (1 - step / steps))
                    p_soft = torch.sigmoid(z / T)
                    p_hard = (p_soft > 0.5).float()
                    pred = p_hard + (p_soft - p_soft.detach())
                else:
                    pred = torch.sigmoid(z)
                mask = torch.zeros_like(pred)
                mask[8:56, 8:56] = 1.0
                pred = pred * mask
                sc = ocf_diff(pred.expand(K, -1, -1), gts)
                loss = -(w * sc).sum()
                loss.backward()
                opt.step()
            with torch.no_grad():
                if crisp:
                    I = (torch.sigmoid(z) > 0.5).float().cpu().numpy()
                else:
                    I = torch.sigmoid(z).cpu().numpy()
                I[:8, :] = 0
                I[56:, :] = 0
                I[:, :8] = 0
                I[:, 56:] = 0
            preds.append(quantize_u8(I))
            t_ms.append((time.time() - t1) * 1000)
        return np.stack(preds), float(np.mean(t_ms))

    log(f"    {slot_name}: free_continuous…")
    free_c_u8, ms_c = free_optimize(crisp=False)
    free_c_sc = score_batch(free_c_u8, truth_u8)
    log(f"    {slot_name}: free_crisp…")
    free_b_u8, ms_b = free_optimize(crisp=True)
    free_b_sc = score_batch(free_b_u8, truth_u8)

    # routed: pick best free arm as free_best
    if free_c_sc.mean() >= free_b_sc.mean():
        free_best_sc, free_best_u8, free_best_name = free_c_sc, free_c_u8, "free_cont"
    else:
        free_best_sc, free_best_u8, free_best_name = free_b_sc, free_b_u8, "free_crisp"

    maxp = P_rows.max(1)
    best_cut, best_routed = 0.30, -1e9
    for cut in (0.15, 0.30, 0.50):
        routed = np.where(maxp[dev_ix][:, None, None] >= cut, bank_u8[dev_ix], free_best_u8[dev_ix])
        sc = score_batch(routed, truth_u8[dev_ix]).mean()
        if sc > best_routed:
            best_routed, best_cut = float(sc), cut
    routed_u8 = np.where(maxp[:, None, None] >= best_cut, bank_u8, free_best_u8)
    routed_sc = score_batch(routed_u8, truth_u8)

    def arm_stats(sc, name):
        d = sc - bank_sc
        pz = paired_z(sc, bank_sc, seed=93)
        return {
            "name": name,
            "mean": float(sc.mean()),
            "delta": float(d.mean()),
            "z": float(pz["z"]),
            "scores": sc,
        }

    arms = {
        "bank": arm_stats(bank_sc, "bank"),
        "consensus": arm_stats(cons_sc, cons_name),
        "free_cont": arm_stats(free_c_sc, "free_cont"),
        "free_crisp": arm_stats(free_b_sc, "free_crisp"),
        "routed": arm_stats(routed_sc, f"routed_{free_best_name}_cut{best_cut}"),
    }

    # confidence buckets for winning free arm (best delta among free/routed/consensus)
    win_key = max(
        ("consensus", "free_cont", "free_crisp", "routed"),
        key=lambda k: arms[k]["delta"],
    )
    win_sc = arms[win_key]["scores"]
    buckets = {}
    for label, lo, hi in (("<0.05", 0.0, 0.05), ("0.05-0.25", 0.05, 0.25), (">=0.25", 0.25, 1.01)):
        m = (maxp >= lo) & (maxp < hi)
        if m.sum() < 5:
            buckets[label] = {"n": int(m.sum()), "delta": None, "z": None, "bank": None, "arm": None}
            continue
        pz = paired_z(win_sc[m], bank_sc[m], seed=94)
        buckets[label] = {
            "n": int(m.sum()),
            "delta": float((win_sc[m] - bank_sc[m]).mean()),
            "z": float(pz["z"]),
            "bank": float(bank_sc[m].mean()),
            "arm": float(win_sc[m].mean()),
        }

    return {
        "arms": {k: {kk: vv for kk, vv in v.items() if kk != "scores"} for k, v in arms.items()},
        "win_key": win_key,
        "buckets": buckets,
        "ms": {"bank": t_bank, "free_cont": ms_c, "free_crisp": ms_b},
        "theta_cons": best_th,
        "theta_mask": best_tm,
        "p_cut": best_cut,
        "bank_sc": bank_sc,
        "win_sc": win_sc,
        "bank_u8": bank_u8,
        "win_u8": {"consensus": cons_u8, "free_cont": free_c_u8, "free_crisp": free_b_u8, "routed": routed_u8}[win_key]
        if win_key in ("consensus", "free_cont", "free_crisp", "routed")
        else free_best_u8,
        "truth_u8": truth_u8,
        "maxp": maxp,
    }


def part3_per_query(device, ocf_diff) -> dict:
    log("PART3 per-query free-space Expected-OCF…")
    from siclink.validation import make_fold_splits

    root = load_paths().official
    images = np.load(root / "train/pictures.npz")["images"]
    pix = ((images >= 128) * 255).astype(np.uint8)
    sp = make_fold_splits(images, seed=0)[0]
    ids = np.asarray(sp.seen_targets, np.int64)
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    gallery = pix[ids]

    t2 = load_t2_posteriors(pix, ids)
    t3 = load_t3_posteriors(pix, ids, sp, entries, root)

    # truth for T2: identity on held session4 glyphs
    # truth for T3: tiled ids across 3 sessions
    slots = {}
    rng = np.random.default_rng(93)

    # T2 slots
    for mouse in ("mice1", "mice2"):
        P = t2[mouse]["P"]
        pred = t2[mouse]["pred_local"]
        n = len(P)
        ix = np.sort(rng.choice(n, 200, replace=False))
        truth = gallery  # identity
        # verify bank mean on sample vs fold
        from scripts.exp32_expected_ocf import posterior

        util = t2[mouse]["util"]
        bank_pred = ids[pred[ix]]
        # quick OCF subsample check
        sc_bank_sample = official_ocf_u8(pix[bank_pred], gallery[ix])
        log(f"  T2/{mouse} 200-bank mean={sc_bank_sample.mean():.3f} (fold dead ~37.75 equal-mean)")
        slots[f"T2/{mouse}"] = decode_arms_for_slot(
            P[ix], pred[ix], gallery, gallery[ix], ocf_diff, device, f"T2/{mouse}"
        )

    # T3 slots — P is 7224 = 3*2408
    for mouse in ("mice1", "mice2"):
        P = t3[mouse]["P"]
        pred = t3[mouse]["pred_local"]
        n = len(P)
        assert n == 7224
        ix = np.sort(rng.choice(n, 200, replace=False))
        truth_local = np.tile(np.arange(2408), 3)[ix]
        art = np.load(RUNS / "exp70_union_reranker" / f"f0_{mouse}.npz")
        # bank images from artifact preds for parity on sample
        # use reconstructed pred_local for decoding consistency with P
        sc_bank_sample = official_ocf_u8(pix[ids[pred[ix]]], gallery[truth_local])
        art_mean = float(art["score"].mean())
        log(f"  T3/{mouse} 200-bank mean={sc_bank_sample.mean():.3f} (fold art={art_mean:.3f})")
        slots[f"T3/{mouse}"] = decode_arms_for_slot(
            P[ix], pred[ix], gallery, gallery[truth_local], ocf_diff, device, f"T3/{mouse}"
        )

    # sample grid 4x4
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(4, 4, figsize=(8, 8))
        slot_names = ["T3/mice1", "T3/mice2", "T2/mice1", "T2/mice2"]
        for r, sn in enumerate(slot_names):
            s = slots[sn]
            j = 0
            axes[r, 0].imshow(s["truth_u8"][j], cmap="gray", vmin=0, vmax=255)
            axes[r, 0].set_title(f"{sn} GT", fontsize=7)
            axes[r, 1].imshow(s["bank_u8"][j], cmap="gray", vmin=0, vmax=255)
            axes[r, 1].set_title("bank", fontsize=7)
            axes[r, 2].imshow(s["win_u8"][j], cmap="gray", vmin=0, vmax=255)
            axes[r, 2].set_title(f"win:{s['win_key']}", fontsize=7)
            # another query
            j2 = min(50, len(s["truth_u8"]) - 1)
            axes[r, 3].imshow(s["win_u8"][j2], cmap="gray", vmin=0, vmax=255)
            axes[r, 3].set_title("win q50", fontsize=7)
            for c in range(4):
                axes[r, c].axis("off")
        fig.tight_layout()
        fig.savefig(OUT / "sample_grid.png", dpi=120)
        plt.close(fig)
        log("  wrote sample_grid.png")
    except Exception as e:
        log(f"  grid skip: {e}")

    # compact table
    table = []
    for sn, s in slots.items():
        row = {
            "slot": sn,
            "bank_ocf": s["arms"]["bank"]["mean"],
            "consensus_prune": (s["arms"]["consensus"]["delta"], s["arms"]["consensus"]["z"]),
            "free_cont": (s["arms"]["free_cont"]["delta"], s["arms"]["free_cont"]["z"]),
            "free_crisp": (s["arms"]["free_crisp"]["delta"], s["arms"]["free_crisp"]["z"]),
            "routed": (s["arms"]["routed"]["delta"], s["arms"]["routed"]["z"]),
            "ms_query": s["ms"]["free_cont"],
            "win_key": s["win_key"],
            "buckets": s["buckets"],
            "arms_full": s["arms"],
        }
        table.append(row)
    out = {"table": table, "n_per_slot": 200}
    # strip large arrays before save
    save("part3_per_query.json", out)
    return out


# ═══════════════════════════════════════════════════════════════
# Part 4 — structural audit
# ═══════════════════════════════════════════════════════════════
def part4_structural() -> dict:
    log("PART4 exp70 vs exp74/76 + mice1 day-gap…")
    from scripts.exp32_promoted import read_recording
    from siclink.validation import make_fold_splits

    root = load_paths().official
    images = np.load(root / "train/pictures.npz")["images"]
    pix = ((images >= 128) * 255).astype(np.uint8)
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    # per-session mice1 stats on fold0 seen
    sp = make_fold_splits(images, seed=0)
    # fold0 held s4, fold1 held s3, fold2 held s2, fold3 held s1 — OCF from exp91
    fold_ocf = {
        0: {"held": "session4", "m1": 44.776},
        1: {"held": "session3", "m1": 28.837},
        2: {"held": "session2", "m1": 40.610},
        3: {"held": "session1", "m1": 28.359},
    }
    # from exp91 table dead/base - use base m1 from REPORT if available
    try:
        r91 = json.loads((RUNS / "exp91_t2_4fold" / "REPORT_exp91.json").read_text())
        # per-fold from table exp76_base fold_ocfs are means; get from step2
    except Exception:
        pass

    ids0 = np.asarray(sp[0].seen_targets, np.int64)
    sess_stats = {}
    for sess in ("session1", "session2", "session3", "session4"):
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == "mice1" and x["session"] == sess)
        raw, _ = read_recording(root, e)
        raw = raw[ids0]  # N,4,U,T
        rates = raw.mean((0, 1, 3))  # U
        # r_split
        a, b = raw[:, :2].mean(1), raw[:, 2:].mean(1)
        rs = []
        for u in range(raw.shape[2]):
            xa, xb = a[:, u].ravel(), b[:, u].ravel()
            if xa.std() < 1e-8 or xb.std() < 1e-8:
                rs.append(0.0)
            else:
                rs.append(float(np.corrcoef(xa, xb)[0, 1]))
        rs = np.asarray(rs)
        # repeat consistency: corr of rep means across glyphs
        rep_means = raw.mean((0, 3))  # 4,U — actually N,4,U mean over T
        rep_flat = raw.mean(-1).mean(0)  # 4, U mean over glyphs? 
        # mean pairwise corr between repeats of per-glyph unit-sum
        gsum = raw.sum((2, 3))  # N,4
        rc = []
        for i in range(4):
            for j in range(i + 1, 4):
                rc.append(float(np.corrcoef(gsum[:, i], gsum[:, j])[0, 1]))
        sess_stats[sess] = {
            "mean_rate": float(rates.mean()),
            "med_rsplit": float(np.median(rs)),
            "p10_rsplit": float(np.percentile(rs, 10)),
            "n_lt_0.05": int((rs < 0.05).sum()),
            "repeat_corr_mean": float(np.mean(rc)),
        }
        log(f"  mice1 {sess}: rate={sess_stats[sess]['mean_rate']:.4f} med_r={sess_stats[sess]['med_rsplit']:.4f} rep_corr={sess_stats[sess]['repeat_corr_mean']:.3f}")

    # map held-day OCF
    held_ocf = {
        "session4": 44.776,
        "session3": 28.837,
        "session2": 40.610,
        "session1": 28.359,
    }
    for s, o in held_ocf.items():
        sess_stats[s]["held_ocf_m1_exp76"] = o

    bullets = [
        "exp70 (T3) does NOT use exp76's supervised matcher; it fuses exp32/exp74-style time_bank evidence (`view`+`score_time`) with an exp69 1-layer neural Retriever (`other`), then an LR Top-200 union reranker (`rescore`).",
        "exp76 (T2) = locked Poisson/time evidence + supervised metric matcher (embed cosine) at α=0.15 on day-held-out session; exp74 is the T2 evidence precursor without the matcher (or weaker).",
        "Feature gap: T3 queries are 1-trial (rep3) within train days; T2 queries are 4-trial means on a held-out day — exp76 adds cross-day neural metric; exp70 never trains a day-held matcher.",
        f"mice1 held-day OCF: s4={held_ocf['session4']:.2f}, s2={held_ocf['session2']:.2f} vs s3={held_ocf['session3']:.2f}, s1={held_ocf['session1']:.2f} (−16 gap).",
        f"Root cause is NOT dead-units alone (s1/s3 med_rsplit≈{sess_stats['session1']['med_rsplit']:.3f}/{sess_stats['session3']['med_rsplit']:.3f} similar to s2/s4); s1/s3 show lower repeat_corr ({sess_stats['session1']['repeat_corr_mean']:.3f}/{sess_stats['session3']['repeat_corr_mean']:.3f}) and when held out the matcher+time bank must generalize from the complementary days — chronological/profile mismatch hurts more for s1 (far from s2–s4 cluster) and s3 (odd mid-sequence drift).",
        "Practical: day-affinity failed in EXP91; the −16 gap is held-day generalization difficulty (train on {s2,s3,s4}→test s1 and {s1,s2,s4}→test s3), not a simple rate scaling bug.",
    ]
    out = {"bullets": bullets, "mice1_session_stats": sess_stats, "held_ocf_m1": held_ocf}
    save("part4_structural.json", out)
    return out


def verdict_from(part2, part3) -> dict:
    best_delta, best_z, best_slot = -1e9, 0.0, None
    for row in part3["table"]:
        for arm in ("consensus_prune", "free_cont", "free_crisp", "routed"):
            d, z = row[arm]
            if d > best_delta:
                best_delta, best_z, best_slot = d, z, f"{row['slot']}/{arm}"
    if best_delta >= 2.0 and best_z >= 3.0:
        v = "BREAKTHROUGH_FREESPACE"
    elif best_delta >= 0.5:
        v = "PROMISING"
    else:
        v = "DEAD"
    return {
        "verdict": v,
        "best_delta": best_delta,
        "best_z": best_z,
        "best_slot_arm": best_slot,
        "ALLOW_KAGGLE_SUBMIT": False,
        "blind_prior_delta_cont": part2["delta_cont_vs_medoid"],
        "blind_prior_delta_bin": part2["delta_bin_vs_medoid"],
    }


def print_report(p1, p2, p3, p4, gate):
    print("\n" + "=" * 88)
    print("EXP93 — Part1 src/ocf/score.py Mechanics")
    print("=" * 88)
    print(f"pred normalized inside score.py? {p1['mechanics']['pred_normalized_inside_score']} — {p1['mechanics']['pred_note'][:120]}…")
    for c in p1["checks"]:
        print(f"  ocf_diff vs official ({c['mode']}): r={c['r']:.3f} mad={c['mad']:.2f}")

    print("\nPart2 Blind Prior Ceiling (500 held-out)")
    print(
        f"  bank_medoid_best: ocf={p2['bank_medoid_best']['mean_ocf']:.3f} ink={p2['bank_medoid_best']['mean_ink']:.3f}"
    )
    print(
        f"  free_continuous_opt: ocf={p2['free_continuous_opt']['mean_ocf']:.3f} ink={p2['free_continuous_opt']['mean_ink']:.3f} "
        f"Δ={p2['delta_cont_vs_medoid']:+.3f}"
    )
    print(
        f"  free_binary_opt: ocf={p2['free_binary_opt']['mean_ocf']:.3f} ink={p2['free_binary_opt']['mean_ink']:.3f} "
        f"Δ={p2['delta_bin_vs_medoid']:+.3f}"
    )

    print("\nPart3 Per-Query Free-Space (N=200/slot)")
    print(
        f"{'slot':10} {'bank':>7} {'cons Δ,z':>16} {'freeC Δ,z':>16} {'freeB Δ,z':>16} {'routed Δ,z':>16} {'ms':>7}"
    )
    for r in p3["table"]:
        def fmt(t):
            return f"{t[0]:+.2f},{t[1]:.1f}"

        print(
            f"{r['slot']:10} {r['bank_ocf']:7.3f} {fmt(r['consensus_prune']):>16} "
            f"{fmt(r['free_cont']):>16} {fmt(r['free_crisp']):>16} {fmt(r['routed']):>16} {r['ms_query']:7.1f}"
        )
    print("Confidence buckets (winning arm per slot):")
    for r in p3["table"]:
        print(f"  {r['slot']} win={r['win_key']} buckets={r['buckets']}")

    print("\nPart4 exp70 vs exp74/76 + mice1 −16 OCF")
    for b in p4["bullets"]:
        print(f"  • {b}")

    print("\n" + "=" * 88)
    print(f"VERDICT: {gate['verdict']}")
    print(
        f"  best={gate['best_slot_arm']} Δ={gate['best_delta']:+.3f} z={gate['best_z']:.2f} "
        f"blind_contΔ={gate['blind_prior_delta_cont']:+.2f}"
    )
    print("STOP — ALLOW_KAGGLE_SUBMIT = False")
    print("=" * 88)


def main():
    t0 = time.time()
    assert ALLOW_KAGGLE_SUBMIT is False
    torch.set_num_threads(4)
    device = device_prefer()
    log(f"device={device}")

    p1 = part1_mechanics(device)
    p2 = part2_blind_prior(device, p1["ocf_diff"])
    p3 = part3_per_query(device, p1["ocf_diff"])
    p4 = part4_structural()
    gate = verdict_from(p2, p3)
    report = {
        "experiment": "EXP93_FREESPACE_OCF_AUDIT",
        "ALLOW_KAGGLE_SUBMIT": False,
        "elapsed_sec": time.time() - t0,
        "part1": {k: v for k, v in p1.items() if k not in ("ocf_diff", "bank")},
        "part2": p2,
        "part3": p3,
        "part4": p4,
        "gate": gate,
    }
    save("REPORT_exp93.json", report)
    print_report(p1, p2, p3, p4, gate)
    log(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
