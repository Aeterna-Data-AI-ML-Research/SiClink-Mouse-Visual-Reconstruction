#!/usr/bin/env python3
"""EXP230_DIFF_OCF_GRAY_ENGINE — Danskin official-OCF gray engine. Mac MPS only.

EXP93's ocf_diff was an unaligned Soft-IoU surrogate (r = 0.474 / 0.660 vs
src.ocf.score). This run uses the Danskin envelope of the official warp:
argmax pose in no_grad, exact autograd through the winning warp.

Starts from the crisp EXP215 MBR glyph. Tests continuous [0,255] expected-OCF
(STE onto the PNG lattice; posterior-weighted ink on full labeled Task 3).

Local MPS only. Zero cloud GPU. ALLOW_KAGGLE_SUBMIT=False. NO_SUBMIT=True.
Does not submit. After REPORT_exp230.json is written, stop (EXP231 is sibling).
Fails loudly: no silent fallbacks, no proxy scores, no skipped rows.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["NO_SUBMIT"] = "True"
os.environ["ALLOW_KAGGLE_SUBMIT"] = "False"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources/participant_package_en"))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False
assert os.environ["NO_SUBMIT"] == "True"

import numpy as np
import torch

from siclink.exp95a_core.folds import load_fold_ids
from siclink.metrics import eval_ocf_uint8, float_to_uint8_png_pixels
from siclink.ocf_danskin import (
    PARITY_MAX_ABS,
    PARITY_TARGET,
    GlyphBank,
    ocf_diff,
    optimize_expected_ocf,
    ste_uint8,
)
from siclink.paired_gate import paired_sample_bootstrap_z

T0 = time.time()
OUT = ROOT / "runs" / "exp230_diff_ocf_gray"
OUT.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
N_GALLERY = 2408
N_SESS = 3
N_T3_OFFICIAL = 21984
BATCH = 48
AUDIT_N = 16
OPT_ROWS = 16
OPT_K = 8
OPT_STEPS = 4
SEED = 23001


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|+{(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    return o


def atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(obj), indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def require_mps() -> torch.device:
    if not torch.backends.mps.is_available():
        raise RuntimeError("EXP230 requires local MPS. Refusing CPU/CUDA fallback.")
    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible; EXP230 is Mac MPS only (zero cloud GPU).")
    return torch.device("mps")


def official_cpu(pred_u8: np.ndarray, gt_u8: np.ndarray) -> np.ndarray:
    return eval_ocf_uint8(np.asarray(pred_u8, np.uint8), np.asarray(gt_u8, np.uint8), device="cpu", batch_size=4)


def parity_cases(pictures: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bank = np.uint8(pictures[seen] >= 128) * 255
    rng = np.random.default_rng(SEED)
    i = rng.permutation(len(bank))
    binary = bank[i[:32]]
    gray_src = pictures[seen][i[32:96]]
    if not ((gray_src > 0) & (gray_src < 255)).any((1, 2)).all():
        raise RuntimeError("parity gray slice has a fully binary glyph; seed/data mismatch")
    mix = (bank[i[96:128]] * 0.65 + bank[i[128:160]] * 0.25 + bank[i[160:192]] * 0.10).round().astype(np.uint8)
    if not ((mix > 0) & (mix < 255)).any((1, 2)).all():
        raise RuntimeError("parity mix slice is not continuous in [0,255]")
    pred = np.concatenate([binary, gray_src, mix], 0)
    refs = i[192:320]
    if pred.shape != (128, 64, 64) or refs.shape != (128,):
        raise RuntimeError(f"parity batch shape pred={pred.shape} refs={refs.shape}")
    return bank, pred, refs


def danskin_against_bank(
    pred_u8: np.ndarray,
    ids_np: np.ndarray,
    bank: GlyphBank,
    device: torch.device,
    batch: int = BATCH,
    tag: str = "",
) -> np.ndarray:
    pred_f = np.asarray(pred_u8, np.float32) / 255.0
    ids_np = np.asarray(ids_np)
    if len(pred_f) != len(ids_np):
        raise RuntimeError(f"pred/ids length mismatch {len(pred_f)} vs {len(ids_np)}")
    out = np.empty(len(pred_f), np.float64)
    for start in range(0, len(pred_f), batch):
        stop = min(start + batch, len(pred_f))
        q = torch.tensor(pred_f[start:stop], device=device)
        ids = torch.tensor(ids_np[start:stop], device=device, dtype=torch.long)
        with torch.no_grad():
            out[start:stop] = ocf_diff(q, bank, ids).numpy()
        del q, ids
        if device.type == "mps":
            torch.mps.synchronize()
        if tag and (start == 0 or stop % 1024 == 0 or stop == len(pred_f)):
            log(f"  {tag} {stop}/{len(pred_f)}")
    if not np.isfinite(out).all():
        raise RuntimeError(f"non-finite Danskin scores in {tag or 'batch'}")
    return out


def smoke_demo(device: torch.device) -> dict:
    demo = np.load(ROOT / "data/demo_dataset/train/pictures.npz", allow_pickle=False)["images"]
    crisp = np.uint8(demo[:1] >= 128) * 255
    ident = float(official_cpu(crisp, demo[:1])[0])
    if ident != 100.0:
        raise RuntimeError(f"demo identity OCF is {ident}, not 100")
    blank = np.zeros_like(crisp)
    blank_score = float(official_cpu(blank, demo[:1])[0])
    if blank_score != 0.0:
        raise RuntimeError(f"demo blank-vs-char OCF is {blank_score}, not 0")
    mix = (0.85 * (demo[0] >= 128).astype(np.float32) + 0.15 * (demo[1] >= 128).astype(np.float32))
    q = torch.tensor(mix[None], device=device, requires_grad=True)
    g = torch.tensor((demo[:2] >= 128).astype(np.float32), device=device)
    bank = GlyphBank(g)
    s = ocf_diff(q.expand(2, -1, -1), bank, torch.arange(2, device=device))
    s.sum().backward()
    if q.grad is None or not torch.isfinite(q.grad).all() or float(q.grad.norm()) == 0:
        raise RuntimeError("demo Danskin gradient missing/non-finite/zero")
    log(f"smoke demo identity={ident} blank={blank_score} grad_norm={float(q.grad.detach().norm()):.4g} E[OCF]={float(s.detach().mean()):.3f}")
    return dict(identity=ident, blank_vs_char=blank_score, grad_norm=float(q.grad.detach().norm()), mix_expected_ocf=float(s.detach().mean()))


def run_parity(device: torch.device, pictures: np.ndarray, seen: np.ndarray) -> dict:
    gallery, pred, refs = parity_cases(pictures, seen)
    gt = gallery[refs]
    cached = OUT / "reference.npz"
    if cached.exists():
        saved = np.load(cached, allow_pickle=False)
        if np.array_equal(pred, saved["x"]) and np.array_equal(refs, saved["idx"]):
            official = np.asarray(saved["score"], np.float64)
            probe = official_cpu(pred[:8], gt[:8])
            err = np.max(np.abs(probe - official[:8]))
            if err > 1e-8:
                raise RuntimeError(f"cached official scores drifted vs src.ocf.score: {err}")
            log(f"reused cached official scores n=128 (8-pair check max_abs={err:.2e})")
        else:
            official = None
    else:
        official = None
    if official is None:
        log("scoring 128 parity pairs with src.ocf.score (CPU)")
        official = official_cpu(pred, gt)
        np.savez(OUT / "reference.partial.npz", x=pred, idx=refs, score=official)
        (OUT / "reference.partial.npz").replace(cached)
    q = torch.tensor(pred.astype(np.float32) / 255.0, device=device, requires_grad=True)
    g = torch.tensor((gt >= 128).astype(np.float32), device=device)
    t1 = time.time()
    bank = GlyphBank(g)
    score = ocf_diff(q, bank, torch.arange(len(pred), device=device))
    score.sum().backward()
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.time() - t1
    if q.grad is None:
        raise RuntimeError("parity backward produced no gradient")
    grad = q.grad.detach().cpu().numpy()
    norms = np.linalg.norm(grad.reshape(len(pred), -1), axis=1)
    if not np.isfinite(norms).all() or norms.min() <= 0:
        raise RuntimeError(f"parity gradient failed: finite={np.isfinite(norms).all()} min_norm={norms.min()}")
    delta = np.abs(score.detach().cpu().numpy() - official)
    stats = dict(
        n=int(len(pred)),
        max_abs_err=float(delta.max()),
        mean_abs_err=float(delta.mean()),
        target_3e6_pass=bool(delta.max() <= PARITY_TARGET),
        gate_1e4_pass=bool(delta.max() <= PARITY_MAX_ABS),
        grad_norm_ok=True,
        min_grad_norm=float(norms.min()),
        mean_grad_norm=float(norms.mean()),
        time_s=float(elapsed),
        n_binary=32,
        n_gray=64,
        n_mix=32,
        exp93_binary_r=0.47405480613353373,
        exp93_continuous_r=0.6601621594033156,
    )
    np.savez(OUT / "mps_check.npz", delta=delta, norm=norms, score=score.detach().cpu().numpy(), official=official)
    atomic_json(OUT / "mps.json", stats)
    log(f"parity max_abs_err={stats['max_abs_err']:.3e} mean={stats['mean_abs_err']:.3e} grad_min={stats['min_grad_norm']:.4g}")
    if stats["max_abs_err"] > PARITY_MAX_ABS:
        raise RuntimeError(f"Danskin vs src.ocf.score max_abs_err={stats['max_abs_err']} > {PARITY_MAX_ABS}")
    return stats


def load_exp215_block(fold: int, mouse: str, pictures: np.ndarray) -> dict:
    z = np.load(ROOT / ".cache_tmp/exp206_215" / f"e215multiblend_f{fold}_{mouse}.npz", allow_pickle=False)
    pred = np.asarray(z["pred"])
    truth = np.asarray(z["truth"])
    score = np.asarray(z["score"], np.float64)
    if pred.shape != (N_GALLERY * N_SESS,) or truth.shape != pred.shape or score.shape != pred.shape:
        raise RuntimeError(f"EXP215 {fold}/{mouse} shape {pred.shape} {score.shape}")
    seen = load_fold_ids(fold).seen
    if len(seen) != N_GALLERY:
        raise RuntimeError(f"fold {fold} seen={len(seen)}")
    if not np.array_equal(truth, np.tile(seen, N_SESS)):
        raise RuntimeError(f"EXP215 {fold}/{mouse} truth is not tiled seen ids")
    if not np.isin(pred, seen).all():
        raise RuntimeError(f"EXP215 {fold}/{mouse} pred outside seen gallery")
    post = []
    for sess in range(N_SESS):
        p = np.load(
            ROOT / ".cache_tmp/exp216_220" / f"outer_ref_f{fold}_{mouse}_s{sess}.npy",
            mmap_mode="r",
            allow_pickle=False,
        )
        if p.shape != (N_GALLERY, N_GALLERY):
            raise RuntimeError(f"posterior {fold}/{mouse}/s{sess} shape {p.shape}")
        row = np.asarray(p)
        if not np.isfinite(row).all():
            raise RuntimeError(f"non-finite posterior {fold}/{mouse}/s{sess}")
        s = row.sum(1)
        if np.max(np.abs(s - 1.0)) > 2e-5:
            raise RuntimeError(f"posterior rows not normalized {fold}/{mouse}/s{sess} max|sum-1|={np.max(np.abs(s-1))}")
        post.append(row)
    gallery = np.uint8(pictures[seen] >= 128) * 255
    mbr = gallery[np.searchsorted(seen, pred)]
    truth_img = gallery[np.searchsorted(seen, truth)]
    ink = gallery.reshape(N_GALLERY, -1).astype(np.float32) / 255.0
    gray_blocks = []
    for sess, p in enumerate(post):
        mix = p @ ink
        gray_blocks.append(np.clip(np.round(mix * 255.0), 0, 255).astype(np.uint8).reshape(-1, 64, 64))
    gray = np.concatenate(gray_blocks, 0)
    if gray.shape != (N_GALLERY * N_SESS, 64, 64):
        raise RuntimeError(f"gray shape {gray.shape}")
    return dict(pred=pred, truth=truth, mbr_score=score, mbr=mbr, truth_img=truth_img, gray=gray, seen=seen, post=post)


def optimize_demo(device: torch.device, pictures: np.ndarray, seen: np.ndarray) -> dict:
    gallery = np.uint8(pictures[seen] >= 128) * 255
    rng = np.random.default_rng(SEED)
    blocks = []
    for mouse in MICE:
        for sess in range(N_SESS):
            path = ROOT / ".cache_tmp/exp216_220" / f"inner_ref_f0_{mouse}_s{sess}.npy"
            if not path.exists():
                raise RuntimeError(f"missing inner posterior {path}")
            blocks.append(np.load(path, mmap_mode="r", allow_pickle=False))
    P = np.stack([np.asarray(blocks[i // N_GALLERY][i % N_GALLERY]) for i in rng.choice(N_GALLERY * N_SESS, OPT_ROWS, replace=False)])
    if np.max(np.abs(P.sum(1) - 1.0)) > 2e-5:
        raise RuntimeError("inner posterior rows not normalized")
    ids_np = np.argsort(-P, axis=1, kind="stable")[:, :OPT_K].copy()
    w_np = np.take_along_axis(P, ids_np, axis=1)
    w_np = w_np / w_np.sum(1, keepdims=True)
    util_path = ROOT / "runs/exp228_whitened_v1_cnn/strict/utility_t3.npy"
    if not util_path.exists():
        raise RuntimeError(f"missing {util_path}")
    U = np.load(util_path, allow_pickle=False)
    if U.shape != (N_GALLERY, N_GALLERY):
        raise RuntimeError(f"utility_t3 shape {U.shape}")
    mbr = (P @ U.T).argmax(1)
    unique, inv = np.unique(ids_np, return_inverse=True)
    start = torch.tensor(gallery[mbr].astype(np.float32) / 255.0, device=device)
    bank = GlyphBank(torch.tensor(gallery[unique].astype(np.float32) / 255.0, device=device))
    ids = torch.tensor(inv.reshape(OPT_ROWS, OPT_K), device=device)
    w = torch.tensor(w_np, device=device)
    with torch.no_grad():
        before = []
        for j in range(0, OPT_ROWS, 8):
            sl = slice(j, min(j + 8, OPT_ROWS))
            q = ste_uint8(start[sl])[:, None].expand(-1, OPT_K, -1, -1).reshape(-1, 64, 64)
            sc = ocf_diff(q, bank, ids[sl].reshape(-1))
            before.append((sc.view(-1, OPT_K) * w[sl].cpu().to(dtype=sc.dtype)).sum(1).numpy())
        before = np.concatenate(before)
    log(f"optimize demo start E[OCF]={before.mean():.3f} on {OPT_ROWS} rows K={OPT_K} steps={OPT_STEPS}")
    t1 = time.time()
    gray = optimize_expected_ocf(start, bank, ids, w, steps=OPT_STEPS, peak=0.25, chunk_pairs=OPT_K * 8)
    if device.type == "mps":
        torch.mps.synchronize()
    elapsed = time.time() - t1
    gray_np = gray.cpu().numpy()
    with torch.no_grad():
        after = []
        g = torch.tensor(gray_np.astype(np.float32) / 255.0, device=device)
        for j in range(0, OPT_ROWS, 8):
            sl = slice(j, min(j + 8, OPT_ROWS))
            q = ste_uint8(g[sl])[:, None].expand(-1, OPT_K, -1, -1).reshape(-1, 64, 64)
            sc = ocf_diff(q, bank, ids[sl].reshape(-1))
            after.append((sc.view(-1, OPT_K) * w[sl].cpu().to(dtype=sc.dtype)).sum(1).numpy())
        after = np.concatenate(after)
    np.savez(OUT / "optimize_demo.npz", gray=gray_np, mbr=gallery[mbr], before=before, after=after, ids=ids_np, w=w_np)
    out = dict(
        rows=OPT_ROWS,
        K=OPT_K,
        steps=OPT_STEPS,
        init="EXP215-style MBR on inner posterior",
        before_mean=float(before.mean()),
        after_mean=float(after.mean()),
        delta_mean=float((after - before).mean()),
        n_improved=int((after > before + 1e-6).sum()),
        seconds=float(elapsed),
        uint8_changed=int((gray_np != gallery[mbr]).any((1, 2)).sum()),
    )
    log(f"optimize demo E[OCF] {out['before_mean']:.3f} -> {out['after_mean']:.3f} Δ={out['delta_mean']:.3f} in {elapsed:.1f}s")
    return out


def run_task3(device: torch.device, pictures: np.ndarray) -> dict:
    folds = {}
    all_mbr = []
    all_gray = []
    for fold in (0, 1):
        mbr_parts = []
        gray_parts = []
        mice = {}
        seen = load_fold_ids(fold).seen
        gallery_u8 = np.uint8(pictures[seen] >= 128) * 255
        log(f"building fold-{fold} GlyphBank G={len(seen)} on MPS")
        gallery_bank = GlyphBank(torch.tensor(gallery_u8.astype(np.float32) / 255.0, device=device))
        if device.type == "mps":
            torch.mps.synchronize()
        for mouse in MICE:
            log(f"T3 fold {fold} {mouse}: expected-ink gray from EXP215 MBR / outer posterior")
            blk = load_exp215_block(fold, mouse, pictures)
            truth_ids = np.tile(np.arange(N_GALLERY), N_SESS)
            gray_scores = danskin_against_bank(blk["gray"], truth_ids, gallery_bank, device, tag=f"f{fold}_{mouse}")
            audit_ix = np.linspace(0, len(gray_scores) - 1, AUDIT_N, dtype=int)
            audit = official_cpu(blk["gray"][audit_ix], blk["truth_img"][audit_ix])
            audit_err = float(np.max(np.abs(audit - gray_scores[audit_ix])))
            if audit_err > PARITY_MAX_ABS:
                raise RuntimeError(f"full T3 audit vs src.ocf.score {fold}/{mouse} max_abs={audit_err}")
            gate = paired_sample_bootstrap_z(
                gray_scores.reshape(N_SESS, N_GALLERY).mean(0),
                blk["mbr_score"].reshape(N_SESS, N_GALLERY).mean(0),
                seed=SEED + fold,
            )
            row = dict(
                rows=int(len(gray_scores)),
                mbr_ocf=float(blk["mbr_score"].mean()),
                gray_ocf=float(gray_scores.mean()),
                audit_n=AUDIT_N,
                audit_max_abs_err=audit_err,
                gray_uint8_changed=int((blk["gray"] != blk["mbr"]).any((1, 2)).sum()),
                **gate,
            )
            mice[mouse] = row
            mbr_parts.append(blk["mbr_score"])
            gray_parts.append(gray_scores)
            np.savez(
                OUT / f"t3_f{fold}_{mouse}.npz",
                gray=blk["gray"],
                mbr=blk["mbr"],
                truth=blk["truth"],
                pred=blk["pred"],
                mbr_score=blk["mbr_score"],
                gray_score=gray_scores,
            )
            log(f"  {mouse} MBR {row['mbr_ocf']:.4f} gray {row['gray_ocf']:.4f} Δ={row['delta_mean']:.4f} z={row['z']:.2f} audit={audit_err:.2e}")
        mbr = np.concatenate(mbr_parts)
        gray = np.concatenate(gray_parts)
        pooled = paired_sample_bootstrap_z(
            gray.reshape(2 * N_SESS, N_GALLERY).mean(0),
            mbr.reshape(2 * N_SESS, N_GALLERY).mean(0),
            seed=SEED + 10 + fold,
        )
        folds[str(fold)] = dict(mice=mice, pooled=dict(rows=int(len(gray)), mbr_ocf=float(mbr.mean()), gray_ocf=float(gray.mean()), **pooled))
        all_mbr.append(mbr)
        all_gray.append(gray)
        del gallery_bank
        if device.type == "mps":
            torch.mps.empty_cache()
        log(f"fold {fold} pooled MBR {mbr.mean():.4f} gray {gray.mean():.4f} Δ={pooled['delta_mean']:.4f} z={pooled['z']:.2f}")
    mbr = np.concatenate(all_mbr)
    gray = np.concatenate(all_gray)
    return dict(
        official_test_n=N_T3_OFFICIAL,
        labeled_cv_n=int(len(gray)),
        mechanism="posterior-weighted ink in [0,255], STE/uint8, start=EXP215 MBR identity for decode; gray is E_y[glyph]",
        mbr_ocf=float(mbr.mean()),
        gray_ocf=float(gray.mean()),
        **paired_sample_bootstrap_z(gray, mbr, seed=SEED + 99),
        folds=folds,
    )


def main() -> None:
    torch.set_num_threads(2)
    device = require_mps()
    paths = load_paths()
    log(f"EXP230 start MPS={device} official={paths.official} NO_SUBMIT=True")
    smoke = smoke_demo(device)
    pictures = np.load(paths.official / "train/pictures.npz", allow_pickle=False)["images"]
    if pictures.shape != (2748, 64, 64):
        raise RuntimeError(f"pictures shape {pictures.shape}")
    seen0 = load_fold_ids(0).seen
    parity = run_parity(device, pictures, seen0)
    opt = optimize_demo(device, pictures, seen0)
    task3 = run_task3(device, pictures)
    wall = time.time() - T0
    engine_pass = bool(parity["gate_1e4_pass"] and parity["grad_norm_ok"])
    gray_helps = task3["delta_mean"] >= 0.30 and task3["z"] >= 2.5
    verdict = "ENGINE_PASS_GRAY_LIFT" if engine_pass and gray_helps else ("ENGINE_PASS_GRAY_KILL" if engine_pass else "ENGINE_FAIL")
    report = dict(
        experiment="EXP230_DIFF_OCF_GRAY_ENGINE",
        ALLOW_KAGGLE_SUBMIT=False,
        NO_SUBMIT=True,
        device="mps",
        method="Danskin envelope subgradient: no_grad argmax warp, autograd through winning warp; SciPy kernels = src.ocf.ocf_native",
        why_exp93_failed="ocf_diff was unaligned Soft-IoU on oriented magnitudes; r=0.474 binary / 0.660 continuous vs src.ocf.score",
        smoke=smoke,
        parity=parity,
        optimize_demo=opt,
        task3=task3,
        submitted=False,
        wall_time_s=float(wall),
        verdict=verdict,
    )
    atomic_json(OUT / "REPORT_exp230.json", report)
    log(f"wrote {OUT / 'REPORT_exp230.json'} verdict={verdict} wall={wall / 60:.1f}m")
    if not engine_pass:
        raise SystemExit("EXP230 engine parity/gradient failed")


if __name__ == "__main__":
    main()
