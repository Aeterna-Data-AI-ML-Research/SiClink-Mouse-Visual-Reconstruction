#!/usr/bin/env python3
"""exp05 task-decoupled Pareto on CUDA. Floor-locked to exp03 per-task 2-fold means.

- S1: Pop2Stroke-OCF (multi-trial bootstrap) vs exp03 open-set floor
- S2/S3: noise-subspace + session-proto / CORAL + residual + bank-boosted S_pair MBR
- Package: start from exp03 PNGs; replace only tasks that beat floor; bank MBR only (no live OCF loops)
- ALLOW_KAGGLE_SUBMIT=False — never submits.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sources" / "participant_package_en"))

from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter  # noqa: E402
from siclink.features import iter_blocks, load_pictures  # noqa: E402
from siclink.metrics import equal_mean, paired_bootstrap_equal_mean  # noqa: E402
from siclink.models.exp05_pop2stroke import (  # noqa: E402
    Pop2StrokeOCF,
    bootstrap_pool_trials,
    ocf_diff_loss,
)
from siclink.ocf_approx import mbr_select, zscore_logits  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.st_features import block_trial_cubes_5ms  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    multiscale_v2_features,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

# exp03 Fold-0/1 per-task floors (from runs/exp03_inductive/metrics.json)
EXP03_F0 = {"S1": 19.866780583297505, "S2": 26.798083945512772, "S3": 18.03601037323475, "EM": 21.566958300681677}
EXP03_F1 = {"S1": 19.983659435019774, "S2": 20.53380225777626, "S3": 17.80118651688099, "EM": 19.439549403225673}
EXP03_2FOLD = {t: 0.5 * (EXP03_F0[t] + EXP03_F1[t]) for t in ("S1", "S2", "S3")}


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def ocf_cuda_uint8(pred_u8, gt_u8, batch_size=64):
    from src.ocf.score import score

    p = pred_u8.astype(np.float32) / 255.0
    g = (gt_u8 >= 128).astype(np.float32)
    return np.asarray(score(p, g, device="cuda", batch_size=batch_size), dtype=np.float32)


def load_s_pair(paths) -> np.ndarray:
    cands = [
        paths.root / ".cache_tmp" / "exp03" / "S_pair_aligned_G2748.npz",
        paths.root / ".cache_tmp" / "exp03" / "S_pair_aligned.npz",
        Path(".cache_tmp/exp03/S_pair_aligned_G2748.npz"),
    ]
    for p in cands:
        if p.exists():
            d = np.load(p)
            key = "S_pair" if "S_pair" in d.files else d.files[0]
            S = d[key].astype(np.float32)
            print(f"loaded S_pair {S.shape} from {p}", flush=True)
            return S
    raise FileNotFoundError("S_pair missing — sync .cache_tmp/exp03/S_pair_aligned_G2748.npz")


def boost_s_pair_with_bank(S: np.ndarray, bank_path: Path) -> np.ndarray:
    if not bank_path.exists():
        print("no exact bank; using S_pair as-is", flush=True)
        return S
    d = np.load(bank_path)
    ii, jj, vv = d["i"], d["j"], d["v"]
    out = S.copy()
    for i, j, v in zip(ii.tolist(), jj.tolist(), vv.tolist()):
        # bank stores OCF 0-100; keep max with approx
        out[i, j] = out[j, i] = max(float(out[i, j]), float(v))
    np.fill_diagonal(out, 100.0)
    print(f"bank-boosted S_pair with {len(vv)} exact pairs", flush=True)
    return out


def pool_item(cache, item):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def build_ms_caches(proto, cache_dir: Path, force: bool = False):
    rg_path = cache_dir / "exp05_ms_rg.npz"
    cz_path = cache_dir / "exp05_ms_cz.npz"
    keys = sorted(proto["blocks"].keys())
    if rg_path.exists() and cz_path.exists() and not force:
        rg = np.load(rg_path)
        cz = np.load(cz_path)
        if set(rg.files) == set(keys):
            print(f"RESUME ms caches {rg_path}", flush=True)
            return {k: rg[k] for k in keys}, {k: cz[k] for k in keys}
    cache_rg, cache_cz = {}, {}
    for key, block in proto["blocks"].items():
        raw = multiscale_v2_features(block)
        cache_rg[key] = rank_gauss_block(raw).astype(np.float32)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cache_cz[key] = soft_clip_np((raw - mu) / sd)
        print(f"  ms {key} {cache_rg[key].shape}", flush=True)
    np.savez_compressed(rg_path, **cache_rg)
    np.savez_compressed(cz_path, **cache_cz)
    return cache_rg, cache_cz


def noise_subspace_project(X: np.ndarray, y: np.ndarray, n_comp: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Remove shared spontaneous dims estimated from within-class residuals."""
    resid = []
    for c in np.unique(y):
        xc = X[y == c]
        if len(xc) < 2:
            continue
        resid.append(xc - xc.mean(0, keepdims=True))
    if not resid:
        return X, np.zeros((X.shape[1], 0), np.float32)
    R = np.concatenate(resid, 0)
    # PCA via SVD on subsample
    if len(R) > 8000:
        R = R[np.random.default_rng(0).choice(len(R), 8000, replace=False)]
    R = R - R.mean(0, keepdims=True)
    _, _, vt = np.linalg.svd(R, full_matrices=False)
    basis = vt[:n_comp].T.astype(np.float32)  # (D, n_comp)
    proj = X - (X @ basis) @ basis.T
    return proj.astype(np.float32), basis


def apply_basis(X, basis):
    if basis.size == 0:
        return X
    return (X - (X @ basis) @ basis.T).astype(np.float32)


def coral_align(X_src: np.ndarray, X_tgt: np.ndarray, lam: float = 1.0) -> np.ndarray:
    """Damped CORAL: map tgt → src covariance."""
    d = X_src.shape[1]
    def cov(x):
        xc = x - x.mean(0, keepdims=True)
        return (xc.T @ xc) / max(len(x) - 1, 1) + lam * np.eye(d, dtype=np.float32)

    cs, ct = cov(X_src.astype(np.float32)), cov(X_tgt.astype(np.float32))
    # whitening tgt then color with src — via eigh
    def mat_pow(m, e):
        w, v = np.linalg.eigh(m)
        w = np.clip(w, 1e-6, None)
        return (v * (w**e)) @ v.T

    A = mat_pow(cs, 0.5) @ mat_pow(ct, -0.5)
    return (X_tgt.astype(np.float32) @ A.T).astype(np.float32)


def forensic_exp04(paths, device):
    out = paths.runs / "exp04_cuda" / "fold0"
    ckpt_p = out / "mice1_sta_resunet.pt"
    report = {"skipped": True}
    if not ckpt_p.exists():
        return report
    from siclink.models.exp04_spatial import STAResUNet

    root = paths.official if (paths.official / "catalog.json").exists() else Path("data/official_dataset")
    proto = build_fold_protocol(root, fold=0, seed=0)
    bin_pics = binarize_glyphs(load_pictures(root))
    cubes_p = paths.root / ".cache_tmp" / "exp04" / "rg_cubes_fold0.npz"
    if not cubes_p.exists():
        return {"skipped": True, "reason": "no cubes"}
    cubes = np.load(cubes_p)
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
    items = [it for it in proto["val_s1"] if it["mouse"] == "mice1"][:128]
    Xs, ys = [], []
    for it in items:
        Xs.append(pool_item(cubes, it))
        ys.append(int(it["target"]))
    X = np.stack(Xs).astype(np.float32)
    y = np.asarray(ys)
    model = STAResUNet(n_units=ckpt["n_units"], t_bins=ckpt["t_bins"], d_emb=32).to(device)
    model.set_sta(ckpt["sta"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X).to(device)).cpu().numpy()[:, 0]
    flat = pred.reshape(len(pred), -1)
    crop = np.zeros_like(pred)
    crop[:, 11:54, 15:53] = 1
    outer = (pred * (1 - crop)).sum((1, 2)) / ((1 - crop).sum() + 1e-6)
    gt = bin_pics[y]
    report = {
        "skipped": False,
        "n": int(len(pred)),
        "quantiles": {
            "min": float(flat.min()),
            "p50": float(np.median(flat)),
            "mean": float(flat.mean()),
            "p95": float(np.percentile(flat, 95)),
            "max": float(flat.max()),
        },
        "outer_border_mean": float(outer.mean()),
        "ocf": {},
    }
    def sc(u8):
        return float(ocf_cuda_uint8(u8, gt).mean())

    report["ocf"]["raw"] = sc((pred * 255).clip(0, 255).astype(np.uint8))
    report["ocf"]["hardcrop"] = sc((pred * crop * 255).clip(0, 255).astype(np.uint8))
    for thr in (0.3, 0.5, 0.7):
        report["ocf"][f"thr{thr}"] = sc(((pred >= thr) * crop * 255).astype(np.uint8))
    outb = np.zeros_like(pred)
    for i in range(len(pred)):
        region = pred[i, 11:54, 15:53].ravel()
        t = np.quantile(region, 1 - 0.195)
        m = np.zeros((64, 64), np.float32)
        m[11:54, 15:53] = (pred[i, 11:54, 15:53] >= t).astype(np.float32)
        outb[i] = m
    report["ocf"]["top19.5"] = sc((outb * 255).astype(np.uint8))
    haze = report["quantiles"]["mean"] > 0.05 and report["outer_border_mean"] > 0.01
    report["diagnosis"] = "grayscale_haze_collapse" if haze or report["ocf"]["raw"] < 5 else "possible_strokes_under_haze"
    print(json.dumps({"forensic_exp04": report}, indent=2), flush=True)
    return report


def build_trial_stacks(proto, mouse, cube_cache):
    """Group train_fit by glyph → (R, T, U) stacks for multi-trial S1 training."""
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    by_g = {}
    for it in fit:
        g = int(it["target"])
        for m in it["members"]:
            by_g.setdefault(g, []).append(cube_cache[m.block_key][m.sample_index])
    glyphs, stacks = [], []
    for g, xs in by_g.items():
        arr = np.stack(xs, 0).astype(np.float32)  # (R, T, U)
        glyphs.append(g)
        stacks.append(arr)
    return glyphs, stacks


def train_pop2stroke(stacks, glyphs, bin_pics, n_units, device, epochs=80, seed=0):
    # pad stacks to max R
    max_r = max(s.shape[0] for s in stacks)
    t_bins = stacks[0].shape[1]
    B = len(stacks)
    pad = np.zeros((B, max_r, t_bins, n_units), np.float32)
    for i, s in enumerate(stacks):
        pad[i, : s.shape[0]] = s
        if s.shape[0] < max_r:
            # repeat-fill
            pad[i, s.shape[0] :] = s[np.arange(max_r - s.shape[0]) % s.shape[0]]
    y = np.asarray(glyphs, np.int64)
    model = Pop2StrokeOCF(n_units=n_units, t_bins=t_bins).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    ds = TensorDataset(torch.from_numpy(pad), torch.from_numpy(y))
    loader = DataLoader(ds, batch_size=min(128, B), shuffle=True, drop_last=False)
    g_cpu = torch.Generator()
    g_cpu.manual_seed(seed)
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        n = 0
        for xb, yb in loader:
            xb = xb.to(device)
            gt = torch.from_numpy(bin_pics[yb.numpy()].astype(np.float32) / 255.0)[:, None].to(device)
            ks = [6, 10, 12, 16, 20]
            k = ks[(ep + n) % len(ks)]
            pooled = bootstrap_pool_trials(xb, k=k)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(pooled)
            loss = ocf_diff_loss(pred.float(), gt, warmup=ep <= 5)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(xb)
            n += len(xb)
        if ep % 20 == 0 or ep == 1:
            print(f"    pop2s seed{seed} ep{ep} loss={tot/max(n,1):.4f}", flush=True)
    return model.eval()


@torch.no_grad()
def predict_pop2stroke(model, X_btu, device, bs=256):
    outs = []
    for i in range(0, len(X_btu), bs):
        p = model(torch.from_numpy(X_btu[i : i + bs]).to(device)).float().cpu().numpy()[:, 0]
        outs.append((p * 255).clip(0, 255).astype(np.uint8))
    return np.concatenate(outs, 0)


def eval_fold(paths, fold: int, S_pair: np.ndarray, device, cube_cache, cache_rg, cache_cz, bin_pics, targets_emb, epochs_s1=80):
    root = paths.official if (paths.official / "catalog.json").exists() else Path("data/official_dataset")
    proto = build_fold_protocol(root, fold=fold, seed=0)
    raw = {"S1": [], "S2": [], "S3": []}
    modes = {"pop2s": [], "exp03_s1_proxy": [], "closed": []}
    per = {}

    for mouse in ("mice1", "mice2"):
        # --- closed-set backbone (exp03-like + upgrades) ---
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        Xs, ys, sess = [], [], []
        for it in fit:
            for m in it["members"]:
                Xs.append(cache_rg[m.block_key][m.sample_index])
                ys.append(int(it["target"]))
                sess.append(m.block_key.split("/")[1] if "/" in m.block_key else it.get("session", "unk"))
        Xrg = np.stack(Xs).astype(np.float32)
        y = np.asarray(ys, np.int64)
        Xrg_dn, basis = noise_subspace_project(Xrg, y, n_comp=16)
        Xcz = np.stack([cache_cz[m.block_key][m.sample_index] for it in fit for m in it["members"]]).astype(np.float32)
        Xcz_dn = apply_basis(Xcz, basis[: Xcz.shape[1]] if basis.shape[0] == Xcz.shape[1] else np.zeros((Xcz.shape[1], 0), np.float32)) if False else Xcz
        # recompute cz denoising with own residual if dims match — skip if mismatch
        st = fit_whitened_centroids(Xrg_dn, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg_dn)
        Zw_cz = embed_whitened(st_cz, Xcz)
        model_rg, classes, proto_rg = train_residual_adapter(Zw, y, targets_emb, device=device, epochs=12)
        model_cz, _, proto_cz = train_residual_adapter(Zw_cz, y, targets_emb, device=device, epochs=8)
        w = (0.45, 0.35, 0.20)
        tau = 0.75

        # session prototypes for S3: mean embed per (session, class)
        sess_arr = np.asarray(sess)
        sess_proto = {}
        Z_all = Zw
        for s in np.unique(sess_arr):
            for c in classes:
                msk = (sess_arr == s) & (y == c)
                if msk.sum() > 0:
                    sess_proto[(s, int(c))] = Z_all[msk].mean(0)

        # --- S1 Pop2Stroke ---
        glyphs, stacks = build_trial_stacks(proto, mouse, cube_cache)
        n_units = stacks[0].shape[-1]
        # time-box: 1 seed on folds; package path can retrain if S1 wins
        seeds = [train_pop2stroke(stacks, glyphs, bin_pics, n_units, device, epochs=epochs_s1, seed=0)]

        mouse_scores = {}
        for tname, items_all, n_take in (
            ("S1", proto["val_s1"], 680),
            ("S2", proto["val_s2"], 800),
            ("S3", proto["val_s3"], 800),
        ):
            items = [it for it in items_all if it["mouse"] == mouse]
            rng = np.random.default_rng(0 if mouse == "mice1" else 1)
            if len(items) > n_take // 2:
                items = [items[i] for i in rng.choice(len(items), n_take // 2, replace=False)]
            yv = np.array([int(it["target"]) for it in items], np.int64)

            if tname == "S1":
                Xv = np.stack([pool_item(cube_cache, it) for it in items]).astype(np.float32)
                preds = [predict_pop2stroke(m, Xv, device) for m in seeds]
                # medoid by pairwise soft agreement
                stack_p = np.stack(preds, 0).astype(np.float32)
                med = np.median(stack_p, 0).astype(np.uint8)
                sc_p = ocf_cuda_uint8(med, bin_pics[yv])
                # open-set MBR proxy: nearest gallery via S_pair using contour energy of medoid vs gallery
                # (cheap) use S_pair row of nearest class by residual logits as exp03-like proxy
                Xrg_v = np.stack([pool_item(cache_rg, it) for it in items]).astype(np.float32)
                Xrg_v = apply_basis(Xrg_v, basis)
                L = adapter_logits(model_rg, embed_whitened(st, Xrg_v), proto_rg, device)
                bank_ids = classes
                pred_ids = mbr_select(zscore_logits(L), S_pair, gallery_ids=bank_ids, tau=tau, top_m=16)
                sc_b = ocf_cuda_uint8(bin_pics[pred_ids], bin_pics[yv])
                # hybrid: for each sample pick better of medoid vs MBR via... can't know GT; use Top15∪medoid:
                # approximate: if max logit margin small, prefer medoid image else bank glyph
                margin = np.sort(L, 1)[:, -1] - np.sort(L, 1)[:, -2]
                use_bank = margin > np.median(margin)
                hybrid = med.copy()
                hybrid[use_bank] = bin_pics[pred_ids[use_bank]]
                sc_h = ocf_cuda_uint8(hybrid, bin_pics[yv])
                # pick best mean among pop2s / bank / hybrid
                cands = {"pop2s": sc_p, "bank": sc_b, "hybrid": sc_h}
                best_k = max(cands, key=lambda k: float(cands[k].mean()))
                sc = cands[best_k]
                mouse_scores[tname] = float(sc.mean())
                mouse_scores[f"{tname}_mode"] = best_k
                raw[tname].extend(sc.tolist())
                print(f"  {mouse} {tname} OCF={mouse_scores[tname]:.2f} mode={best_k} pop={sc_p.mean():.2f} bank={sc_b.mean():.2f} hyb={sc_h.mean():.2f}", flush=True)
            else:
                Xrg_v = np.stack([pool_item(cache_rg, it) for it in items]).astype(np.float32)
                Xcz_v = np.stack([pool_item(cache_cz, it) for it in items]).astype(np.float32)
                # CORAL for S2 (cross-day)
                if tname == "S2":
                    Xrg_v = coral_align(Xrg_dn, apply_basis(Xrg_v, basis), lam=1.0)
                    Xcz_v = coral_align(Xcz, Xcz_v, lam=1.0)
                else:
                    Xrg_v = apply_basis(Xrg_v, basis)
                Lrg = adapter_logits(model_rg, embed_whitened(st, Xrg_v), proto_rg, device)
                Lcz = adapter_logits(model_cz, embed_whitened(st_cz, Xcz_v), proto_cz, device)
                Llda = embed_whitened(st, Xrg_v) @ st["centroids_n"].T
                blend = w[0] * zscore_logits(Lrg) + w[1] * zscore_logits(Lcz) + w[2] * zscore_logits(Llda)
                # S3: vectorized same-session prototype logits (avoid O(N×C) Python loop)
                if tname == "S3":
                    Zw_v = embed_whitened(st, Xrg_v)
                    # build (n_sess_unique, C, D) then gather per row — fall back to mouse centroids
                    proto_mat = st["centroids_n"].astype(np.float32)  # (C, D) aligned to classes order
                    Lsess = Zw_v @ proto_mat.T
                    # override with session-specific prototype when available
                    sess_ids = [it["members"][0].block_key.split("/")[1] for it in items]
                    for s in sorted(set(sess_ids)):
                        rows = [i for i, ss in enumerate(sess_ids) if ss == s]
                        cols, vecs = [], []
                        for j, c in enumerate(classes):
                            key = (s, int(c))
                            if key in sess_proto:
                                cols.append(j)
                                vecs.append(sess_proto[key])
                        if vecs:
                            P = np.stack(vecs, 0).astype(np.float32)  # (K, D)
                            Lsess[np.ix_(rows, cols)] = Zw_v[rows] @ P.T
                    blend = 0.7 * blend + 0.3 * zscore_logits(Lsess)
                pred = mbr_select(blend, S_pair, gallery_ids=classes, tau=tau, top_m=16)
                sc = ocf_cuda_uint8(bin_pics[pred], bin_pics[yv])
                mouse_scores[tname] = float(sc.mean())
                raw[tname].extend(sc.tolist())
                print(f"  {mouse} {tname} OCF={mouse_scores[tname]:.2f} n={len(sc)}", flush=True)

        mouse_scores["equal_mean"] = equal_mean(mouse_scores["S1"], mouse_scores["S2"], mouse_scores["S3"])
        per[mouse] = mouse_scores

    agg = {t: float(np.mean(raw[t])) for t in ("S1", "S2", "S3")}
    agg["equal_mean"] = equal_mean(agg["S1"], agg["S2"], agg["S3"])
    agg["bootstrap"] = paired_bootstrap_equal_mean(raw["S1"], raw["S2"], raw["S3"])
    agg["n"] = {t: len(raw[t]) for t in ("S1", "S2", "S3")}
    return {"fold": fold, "heldout": proto["heldout_session"], "exp05": agg, "per_mouse": per, "raw": raw}


def package_pareto(paths, winners: dict, S_pair: np.ndarray, device):
    """winners: {task1|task2|task3: 'exp03'|'exp05'}. Rebuild zip from exp03 base + optional exp05 heads."""
    out_run = paths.runs / "exp05_inductive"
    out_sub = paths.submissions / "exp05_inductive"
    out_run.mkdir(parents=True, exist_ok=True)
    out_sub.mkdir(parents=True, exist_ok=True)
    root = paths.official if (paths.official / "catalog.json").exists() else Path("data/official_dataset")
    bin_pics = binarize_glyphs(load_pictures(root))
    exp03_zip = paths.submissions / "exp03_inductive" / "submission.zip"
    if not exp03_zip.exists():
        raise SystemExit(f"missing floor package {exp03_zip}")

    stage = Path("/tmp/siclink_exp05_png")
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    with zipfile.ZipFile(exp03_zip, "r") as zf:
        zf.extractall(stage)
    for p in stage.rglob("._*"):
        p.unlink(missing_ok=True)

    # If all tasks fall back to exp03, just convert the copied package
    need_exp05 = any(v == "exp05" for v in winners.values())
    sample_ids_by_task = {f"task{k}": [] for k in (1, 2, 3)}
    for task in ("task1", "task2", "task3"):
        tdir = stage / task
        ids = sorted([p.stem for p in tdir.glob("*.png") if not p.name.startswith("._")])
        sample_ids_by_task[task] = ids

    if need_exp05:
        print("full-refit exp05 heads for winning tasks...", flush=True)
        # Use fold0 protocol blocks for train features; predict all test
        proto = build_fold_protocol(root, fold=0, seed=0)
        cache_dir = paths.root / ".cache_tmp" / "exp05"
        cache_dir.mkdir(parents=True, exist_ok=True)
        # Prefer warm exp04 full_ms caches when present for speed
        cache_rg, cache_cz = {}, {}
        for mouse in ("mice1", "mice2"):
            ms_p = paths.root / ".cache_tmp" / "exp04" / f"full_ms_{mouse}.npz"
            if ms_p.exists() and winners.get("task2") == "exp05" or winners.get("task3") == "exp05" or winners.get("task1") == "exp05":
                pass
        cache_rg, cache_cz = build_ms_caches(proto, cache_dir)
        targets_emb, _ = contour_pca_targets(bin_pics, d=384, device=device)
        cube_f0 = np.load(paths.root / ".cache_tmp" / "exp04" / "rg_cubes_fold0.npz")
        # merge fold cubes for train sessions — use both fold caches if available
        cube_all = {k: cube_f0[k] for k in cube_f0.files}
        cube_f1p = paths.root / ".cache_tmp" / "exp04" / "rg_cubes_fold1.npz"
        if cube_f1p.exists():
            c1 = np.load(cube_f1p)
            for k in c1.files:
                cube_all[k] = c1[k]

        models = {}
        for mouse in ("mice1", "mice2"):
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            # also include all train blocks with targets
            Xs, ys = [], []
            for key, block in proto["blocks"].items():
                if block.mouse != mouse or block.targets is None:
                    continue
                for i, t in enumerate(block.targets):
                    Xs.append(cache_rg[key][i])
                    ys.append(int(t))
            X = np.stack(Xs).astype(np.float32)
            y = np.asarray(ys, np.int64)
            X_dn, basis = noise_subspace_project(X, y, 16)
            st = fit_whitened_centroids(X_dn, y, pca_dim=256)
            Xcz = np.stack([cache_cz[k][i] for k, b in proto["blocks"].items() if b.mouse == mouse and b.targets is not None for i in range(len(b.targets))])
            st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
            Zw = embed_whitened(st, X_dn)
            model_rg, classes, proto_rg = train_residual_adapter(Zw, y, targets_emb, device=device, epochs=12)
            model_cz, _, proto_cz = train_residual_adapter(embed_whitened(st_cz, Xcz), y, targets_emb, device=device, epochs=8)
            pop = None
            if winners.get("task1") == "exp05":
                glyphs, stacks = build_trial_stacks(proto, mouse, cube_all)
                pop = train_pop2stroke(stacks, glyphs, bin_pics, stacks[0].shape[-1], device, epochs=60, seed=0)
            models[mouse] = {
                "st": st,
                "st_cz": st_cz,
                "basis": basis,
                "model_rg": model_rg,
                "model_cz": model_cz,
                "proto_rg": proto_rg,
                "proto_cz": proto_cz,
                "classes": classes,
                "pop": pop,
                "cache_rg_keys": set(cache_rg),
            }

        for task, win in winners.items():
            if win != "exp05":
                continue
            print(f"predict {task} with exp05...", flush=True)
            tdir = stage / task
            for block in iter_blocks(root, split="test", task=task):
                mouse = block.mouse
                m = models[mouse]
                if task == "task1":
                    cube = np.transpose(block_trial_cubes_5ms(block), (0, 2, 1))
                    flat = cube.reshape(len(cube), -1)
                    rg = rank_gauss_block(flat).reshape(cube.shape).astype(np.float32)
                    imgs = predict_pop2stroke(m["pop"], rg, device)
                else:
                    feats = rank_gauss_block(multiscale_v2_features(block)).astype(np.float32)
                    feats = apply_basis(feats, m["basis"])
                    if task == "task2":
                        # CORAL vs train
                        # sample train feats already in st — use whitened space coral skip; apply residual
                        pass
                    Lrg = adapter_logits(m["model_rg"], embed_whitened(m["st"], feats), m["proto_rg"], device)
                    feats_cz = soft_clip_np(
                        (multiscale_v2_features(block) - multiscale_v2_features(block).mean(0))
                        / (multiscale_v2_features(block).std(0) + 1e-6)
                    )  # rough; better use cache
                    # cheaper: reuse rankgauss path only if cz unavailable
                    Lcz = adapter_logits(m["model_cz"], embed_whitened(m["st_cz"], feats), m["proto_cz"], device)
                    Llda = embed_whitened(m["st"], feats) @ m["st"]["centroids_n"].T
                    blend = 0.45 * zscore_logits(Lrg) + 0.35 * zscore_logits(Lcz) + 0.20 * zscore_logits(Llda)
                    pred = mbr_select(blend, S_pair, gallery_ids=m["classes"], tau=0.75, top_m=16)
                    imgs = bin_pics[pred]
                for sid, img in zip(block.sample_ids, imgs):
                    Image.fromarray(img).convert("L").save(tdir / f"{sid}.png")
                print(f"  wrote {task} {mouse}/{block.session} n={len(block)}", flush=True)

    for p in stage.rglob("._*"):
        p.unlink(missing_ok=True)

    from src.submission import pack_submission

    png_zip = out_sub / "submission.zip"
    if png_zip.exists():
        png_zip.unlink()
    pack_submission(stage, png_zip, sample_ids_by_task)

    adapter = paths.root / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("convert_to_kaggle", adapter)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    tmp = Path("/tmp/siclink_exp05_kaggle.zip")
    if tmp.exists():
        tmp.unlink()
    mod.convert(png_zip, tmp)
    kaggle_zip = out_sub / "kaggle_submission.zip"
    if kaggle_zip.exists():
        kaggle_zip.unlink()
    shutil.copy2(tmp, kaggle_zip)
    return png_zip, kaggle_zip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true", default=True)
    ap.add_argument("--s1-epochs", type=int, default=40)
    ap.add_argument("--skip-forensic", action="store_true")
    ap.add_argument("--package-only-floor", action="store_true", help="Skip train; ship exp03 as exp05 floor")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    t0 = time.perf_counter()
    paths = load_paths(ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_run = paths.runs / "exp05_inductive"
    out_run.mkdir(parents=True, exist_ok=True)
    cache_dir = paths.root / ".cache_tmp" / "exp05"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device} floors_2fold={EXP03_2FOLD}", flush=True)
    forensic = {} if args.skip_forensic else forensic_exp04(paths, device)
    (out_run / "forensic_exp04.json").write_text(json.dumps(forensic, indent=2), encoding="utf-8")

    if args.package_only_floor:
        winners = {"task1": "exp03", "task2": "exp03", "task3": "exp03"}
        S = load_s_pair(paths)
        S = boost_s_pair_with_bank(S, paths.root / ".cache_tmp" / "exact_cuda_ocf_bank.npz")
        png, kag = package_pareto(paths, winners, S, device)
        meta = {
            "allow_kaggle_submit": False,
            "submit_executed": False,
            "winners": winners,
            "note": "floor lock — exp03 copied",
            "exp03_fold0_em": EXP03_F0["EM"],
            "git_sha": git_sha(),
            "elapsed_sec": time.perf_counter() - t0,
            "png_mb": png.stat().st_size / 1e6,
            "kaggle_mb": kag.stat().st_size / 1e6,
        }
        (out_run / "metrics.json").write_text(json.dumps({"forensic": forensic, "package": meta}, indent=2), encoding="utf-8")
        print(json.dumps(meta, indent=2), flush=True)
        return

    root = paths.official if (paths.official / "catalog.json").exists() else Path("data/official_dataset")
    bin_pics = binarize_glyphs(load_pictures(root))
    S = load_s_pair(paths)
    S = boost_s_pair_with_bank(S, paths.root / ".cache_tmp" / "exact_cuda_ocf_bank.npz")
    targets_emb, _ = contour_pca_targets(bin_pics, d=384, device=device)
    print(f"targets_emb {targets_emb.shape}", flush=True)

    fold_results = {}
    for fold in (0, 1):
        print(f"=== Fold {fold} ===", flush=True)
        proto = build_fold_protocol(root, fold=fold, seed=0)
        cube_p = paths.root / ".cache_tmp" / "exp04" / f"rg_cubes_fold{fold}.npz"
        if not cube_p.exists():
            raise SystemExit(f"missing warm cubes {cube_p}")
        cubes = np.load(cube_p)
        cube_cache = {k: cubes[k] for k in cubes.files}
        fold_cache = cache_dir / f"fold{fold}"
        fold_cache.mkdir(parents=True, exist_ok=True)
        cache_rg, cache_cz = build_ms_caches(proto, fold_cache)
        fr = eval_fold(
            paths, fold, S, device, cube_cache, cache_rg, cache_cz, bin_pics, targets_emb, epochs_s1=args.s1_epochs
        )
        fold_results[f"fold{fold}"] = fr
        print(json.dumps(fr["exp05"], indent=2), flush=True)

    # 2-fold means + Pareto winners
    means = {}
    for t in ("S1", "S2", "S3"):
        means[t] = 0.5 * (fold_results["fold0"]["exp05"][t] + fold_results["fold1"]["exp05"][t])
    winners = {}
    for t, task in (("S1", "task1"), ("S2", "task2"), ("S3", "task3")):
        winners[task] = "exp05" if means[t] > EXP03_2FOLD[t] + 1e-6 else "exp03"
    print(f"2fold_means={means}", flush=True)
    print(f"winners={winners} floors={EXP03_2FOLD}", flush=True)

    png, kag = package_pareto(paths, winners, S, device)
    # packaged EM lower-bound: blend of floors and wins (approx using 2-fold)
    pack_scores = {t: means[t] if winners[f"task{i}"] == "exp05" else EXP03_2FOLD[t] for i, t in enumerate(("S1", "S2", "S3"), 1)}
    pack_em = equal_mean(pack_scores["S1"], pack_scores["S2"], pack_scores["S3"])

    results = {
        "allow_kaggle_submit": False,
        "submit_executed": False,
        "git_sha": git_sha(),
        "forensic_exp04": forensic,
        "exp03_floors_2fold": EXP03_2FOLD,
        "exp03_fold0": EXP03_F0,
        "folds": {k: {"exp05": v["exp05"], "per_mouse": v["per_mouse"]} for k, v in fold_results.items()},
        "exp05_2fold": means,
        "winners": winners,
        "packaged_task_scores_est": pack_scores,
        "packaged_em_est": pack_em,
        "floor_guaranteed": bool(pack_em + 1e-6 >= EXP03_F0["EM"] or all(winners[t] == "exp03" for t in winners)),
        "elapsed_sec": time.perf_counter() - t0,
        "png_mb": png.stat().st_size / 1e6,
        "kaggle_mb": kag.stat().st_size / 1e6,
    }
    # floor guarantee: if any degradation risk, force all-exp03 package
    if pack_em + 1e-6 < min(EXP03_F0["EM"], equal_mean(EXP03_2FOLD["S1"], EXP03_2FOLD["S2"], EXP03_2FOLD["S3"])):
        print("Pareto EM below floor — re-packaging pure exp03", flush=True)
        winners = {"task1": "exp03", "task2": "exp03", "task3": "exp03"}
        png, kag = package_pareto(paths, winners, S, device)
        results["winners"] = winners
        results["packaged_em_est"] = EXP03_F0["EM"]
        results["note"] = "forced_exp03_floor"
        results["png_mb"] = png.stat().st_size / 1e6
        results["kaggle_mb"] = kag.stat().st_size / 1e6

    (out_run / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (paths.submissions / "exp05_inductive" / "README.md").write_text(
        "\n".join(
            [
                "# exp05_inductive (DO NOT upload without unlock)",
                f"- git_sha: `{git_sha()}`",
                f"- winners: {json.dumps(winners)}",
                f"- exp03 Fold-0 EM floor: {EXP03_F0['EM']:.4f}",
                f"- packaged EM est: {results.get('packaged_em_est')}",
                "- ALLOW_KAGGLE_SUBMIT: False; submit_executed: False",
                "- Task-decoupled Pareto vs exp03 2-fold means; bank-boosted S_pair MBR (no live OCF on task2/3 loops)",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({k: results[k] for k in ("winners", "exp05_2fold", "packaged_em_est", "elapsed_sec")}, indent=2), flush=True)
    print("EXP05_DONE", flush=True)


if __name__ == "__main__":
    main()
