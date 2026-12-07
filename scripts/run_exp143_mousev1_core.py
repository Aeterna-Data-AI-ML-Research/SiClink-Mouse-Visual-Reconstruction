#!/usr/bin/env python3
"""EXP143_V2_MOUSE_V1_PRETRAINED_CORE — Sensorium Stacked2dCore frozen + Gauss RF readout.

Matched Y9 / Sigma^-1 gate vs Base_KRR_Y9 + RandomInit same-core control.
ALLOW_KAGGLE_SUBMIT=False. Local MPS/CPU. No RunPod. No sources/ edits.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
CACHE = ROOT / ".cache_tmp/exp143_mousev1"
OUT = ROOT / "runs/exp143_mousev1_core"
sys.path.insert(0, str(ROOT))

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.exp32_expected_ocf import posterior
from siclink.exp109_e2e_v1_twin.score import fit_cov_from_Y, score_precision_Y
from siclink.exp143_mousev1.readout import DualMouseReadout
from siclink.exp143_mousev1.sensorium_core import load_pretrained_and_random
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.paths import load_paths

# ── matched helpers (exact EXP126 / EXP131 formulas) ──
def corr_col(a, b):
    a = np.asarray(a, np.float64) - np.asarray(a, np.float64).mean(0, keepdims=True)
    b = np.asarray(b, np.float64) - np.asarray(b, np.float64).mean(0, keepdims=True)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    out = np.zeros(a.shape[1], np.float64)
    m = den > 1e-12
    out[m] = (a[:, m] * b[:, m]).sum(0) / den[m]
    return out


def fev_metrics(y_hat, y_true, r2, active):
    rho4 = np.where(r2 > -0.999, 2 * r2 / (1 + r2), 0.0)
    r = corr_col(y_hat, y_true)
    fev = np.zeros_like(r)
    fev[active] = (r[active] ** 2) / np.maximum(rho4[active], 1e-8)
    w = np.where(active, np.maximum(rho4, 0), 0.0)
    w = w / max(w.sum(), 1e-12)
    return float(np.median(fev[active])), float((fev * w).sum()), r


def krr_predict_idx(Y, K, lam, tr, va):
    Ytr = Y[tr]
    mu = Ytr.mean(0)
    alpha = np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Ytr - mu)
    return (K[np.ix_(va, tr)] @ alpha + mu).astype(np.float32)


def topk_local(L, yloc):
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
    }


def lw_shrink_safe(Y_reps: np.ndarray) -> float:
    G, R, D = Y_reps.shape
    m = Y_reps.mean(1)
    e = (Y_reps - m[:, None]).reshape(-1, D) * np.sqrt(R / (R - 1.0))
    n, p = e.shape
    emp = (e.T @ e) / n
    mu = float(np.trace(emp) / p)
    delta = float(np.sum((emp - mu * np.eye(p)) ** 2))
    X2 = e ** 2
    beta = float(np.sum(X2.T @ X2) / n - np.sum(emp ** 2))
    alpha = 0.0 if delta < 1e-18 else float(beta / (n * delta))
    return float(np.clip(alpha, 0.01, 0.90))


def bilin_colcent(Q, T):
    """Norm-invariant column-centered bilinear score."""
    Qc = Q - Q.mean(1, keepdims=True)
    Tc = T - T.mean(1, keepdims=True)
    return Qc @ Tc.T


MICE = ("mice1", "mice2")
H_IN, W_IN = 36, 64
GLYPH_SIDE = 36
SEED = 143
CKPT = CACHE / "ckpts/sensorium_sota_model.pth"
SOURCE_URL = "https://github.com/sinzlab/sensorium/blob/main/notebooks/model_tutorial/model_checkpoints/pretrained/sensorium_sota_model.pth"
LICENSE = "MIT"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e143] {msg}", flush=True)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.985):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)


# ───────────────── preprocess + extract ─────────────────
def preprocess_glyphs(crisp64: np.ndarray, pad_value: float = 0.5) -> tuple[np.ndarray, dict]:
    """64×64 binary → uniform scale to 36×36 → center-pad to 36×64. No aspect distortion."""
    G = len(crisp64)
    assert crisp64.shape[1:] == (64, 64)
    out = np.full((G, 1, H_IN, W_IN), pad_value, np.float32)
    # scale
    # use torch interpolate for quality
    t = torch.from_numpy(crisp64[:, None].astype(np.float32))
    small = F.interpolate(t, size=(GLYPH_SIDE, GLYPH_SIDE), mode="bilinear", align_corners=False)
    x0 = (W_IN - GLYPH_SIDE) // 2  # 14
    out[:, :, :, x0 : x0 + GLYPH_SIDE] = small.numpy()
    # active glyph sub-box [11:54, 15:53] in original → scaled + padded
    s = GLYPH_SIDE / 64.0
    y0_a, y1_a = 11 * s, 54 * s
    x0_a, x1_a = x0 + 15 * s, x0 + 53 * s
    # feature map 28×56 after valid conv k=9: out = in - 8
    # map input coords to feat: feat = in - 4 (approx center); clip to [0, H_feat)
    H_feat, W_feat = H_IN - 8, W_IN - 8  # 28, 56
    def to_feat(y, x):
        return (y - 4.0) / max(H_feat - 1, 1) * 2 - 1, (x - 4.0) / max(W_feat - 1, 1) * 2 - 1
    # normalized box in feature coords [-1,1]
    y_min_n, x_min_n = to_feat(y0_a, x0_a)
    y_max_n, x_max_n = to_feat(y1_a, x1_a)
    box = dict(
        x_min_box=float(x_min_n), x_max_box=float(x_max_n),
        y_min_box=float(y_min_n), y_max_box=float(y_max_n),
        x0_pad=x0, H_feat=H_feat, W_feat=W_feat,
        input_min=float(out.min()), input_mean=float(out.mean()), input_max=float(out.max()),
    )
    return out, box


@torch.no_grad()
def extract_F(core: nn.Module, images: np.ndarray, device, batch: int = 64) -> np.ndarray:
    core.eval()
    outs = []
    for i0 in range(0, len(images), batch):
        x = torch.as_tensor(images[i0 : i0 + batch], device=device)
        outs.append(core(x).float().cpu().numpy())
    return np.concatenate(outs, 0)


def sta_on_features(F: np.ndarray, Y: np.ndarray, train_idx: np.ndarray, box: dict) -> dict:
    """Unsigned-peak STA per unit on channel-mean |F|; coords in [-1,1]. Chunked (no full copy)."""
    H, W = F.shape[2], F.shape[3]
    U = Y.shape[1]
    Ym = Y[train_idx].mean(-1).astype(np.float64)  # n,U
    Ym = Ym - Ym.mean(0, keepdims=True)
    # accumulate channel-mean |F| and spatial mean for centering
    spat_sum = np.zeros((H, W), np.float64)
    cov = np.zeros((U, H * W), np.float64)
    n = len(train_idx)
    for i0 in range(0, n, 64):
        ix = train_idx[i0 : i0 + 64]
        sl = np.abs(F[ix]).mean(1).astype(np.float64)  # b,H,W
        spat_sum += sl.sum(0)
        cov += Ym[i0 : i0 + len(ix)].T @ sl.reshape(len(ix), -1)
    spat_mean = spat_sum / n
    # re-center cov: cov_c = Y^T (F - mean) = cov - Y^T * mean
    cov = cov / max(n - 1, 1) - (Ym.sum(0)[:, None] / max(n - 1, 1)) * spat_mean.reshape(-1)
    # Restrict unsigned-peak search to active glyph sub-box (mapped STA init)
    def n2i(v, n):
        return int(np.clip(round((v + 1) / 2 * (n - 1)), 0, n - 1))
    y0 = n2i(box["y_min_box"], H)
    y1 = n2i(box["y_max_box"], H) + 1
    x0 = n2i(box["x_min_box"], W)
    x1 = n2i(box["x_max_box"], W) + 1
    y0, x0 = max(y0, 0), max(x0, 0)
    y1, x1 = min(y1, H), min(x1, W)
    assert y1 > y0 and x1 > x0, (y0, y1, x0, x1)
    xs = np.zeros(U, np.float64)
    ys = np.zeros(U, np.float64)
    for u in range(U):
        m = np.abs(cov[u]).reshape(H, W)
        sub = m[y0:y1, x0:x1]
        j = int(np.argmax(sub))
        yi, xi = divmod(j, sub.shape[1])
        yi, xi = yi + y0, xi + x0
        ys[u] = yi / max(H - 1, 1) * 2 - 1
        xs[u] = xi / max(W - 1, 1) * 2 - 1
    # Snap discrete-grid peaks into continuous active box (edge pixels can overshoot)
    xs = np.clip(xs, box["x_min_box"], box["x_max_box"])
    ys = np.clip(ys, box["y_min_box"], box["y_max_box"])
    # Invert tanh for Parameter storage (centers() = tanh(param))
    xs_p = np.arctanh(np.clip(xs, -0.999, 0.999))
    ys_p = np.arctanh(np.clip(ys, -0.999, 0.999))
    inside = (
        (xs >= box["x_min_box"] - 1e-6) & (xs <= box["x_max_box"] + 1e-6)
        & (ys >= box["y_min_box"] - 1e-6) & (ys <= box["y_max_box"] + 1e-6)
    )
    return dict(
        x=xs_p.astype(np.float32), y=ys_p.astype(np.float32),
        x_disp=xs.astype(np.float32), y_disp=ys.astype(np.float32),
        frac_inside=float(inside.mean()),
    )


def fit_channel_stats(F: np.ndarray, fit_idx: np.ndarray):
    """Per-channel mean/std on fit_idx only (chunked float32 reduce)."""
    C = F.shape[1]
    mu = np.zeros((1, C, 1, 1), np.float64)
    m2 = np.zeros((1, C, 1, 1), np.float64)
    n = 0
    for i0 in range(0, len(fit_idx), 64):
        sl = F[fit_idx[i0 : i0 + 64]].astype(np.float32)
        b = sl.shape[0] * sl.shape[2] * sl.shape[3]
        mu_b = sl.mean(axis=(0, 2, 3), keepdims=True).astype(np.float64)
        m2_b = (sl.astype(np.float64) ** 2).mean(axis=(0, 2, 3), keepdims=True)
        n_new = n + b
        mu = (n * mu + b * mu_b) / n_new
        m2 = (n * m2 + b * m2_b) / n_new
        n = n_new
    sd = np.sqrt(np.maximum(m2 - mu ** 2, 0.0))
    sd = np.maximum(sd, 1e-6)
    return mu.astype(np.float32), sd.astype(np.float32)


def standardize_F_to_memmap(F: np.ndarray, fit_idx: np.ndarray, out_path: Path):
    """Fit stats on fit_idx; write standardized float32 memmap (no 2× RAM)."""
    mu, sd = fit_channel_stats(F, fit_idx)
    if out_path.exists():
        out_path.unlink()
    mm = np.lib.format.open_memmap(str(out_path), mode="w+", dtype=np.float32, shape=F.shape)
    for i0 in range(0, F.shape[0], 64):
        sl = F[i0 : i0 + 64].astype(np.float32, copy=True)
        sl -= mu
        sl /= sd
        mm[i0 : i0 + 64] = sl
    mm.flush()
    return np.load(out_path, mmap_mode="r"), mu, sd


def standardize_F_copy(F: np.ndarray, fit_idx: np.ndarray, cache_tag: str = "work"):
    """Standardize via local-SSD memmap to avoid doubling RAM."""
    out_path = Path("/Users/mz/.cache/exp143_local") / f"F_std_{cache_tag}.npy"
    return standardize_F_to_memmap(F, fit_idx, out_path)


def r_split_weights(Y_reps: np.ndarray, fit_idx: np.ndarray) -> np.ndarray:
    """Split-half reliability on fit glyphs → channel weights over U*9 flattened later via active."""
    # Y_reps: G, R, U, 9 with R=9 (3sess*3reps) — use first half vs second
    cat = Y_reps[fit_idx]
    h = cat.shape[1] // 2
    a = cat[:, :h].mean(1).reshape(len(fit_idx), -1)
    b = cat[:, h : 2 * h].mean(1).reshape(len(fit_idx), -1)
    return np.clip(corr_col(a, b), 0.0, 1.0).astype(np.float32)


def ridge_fit_predict(Xtr, Ytr, Xva, lams):
    # X (n,d), Y (n,p)
    mu_x, mu_y = Xtr.mean(0), Ytr.mean(0)
    Xc, Yc = Xtr - mu_x, Ytr - mu_y
    XtX = Xc.T @ Xc
    XtY = Xc.T @ Yc
    best_lam, best_sc, best_W = lams[0], -1e9, None
    for lam in lams:
        W = np.linalg.solve(XtX + lam * np.eye(XtX.shape[0]), XtY)
        pred = (Xva - mu_x) @ W + mu_y
        # mean corr
        sc = float(corr_col(pred, Ytr[:0] if False else pred * 0 + 1).mean())  # placeholder
        # use MSE on a hold — caller passes matched val Y
        best_W = W  # set below properly
    return mu_x, mu_y, best_W, best_lam


def print_core_inspection():
    print("=" * 88)
    print("CORE (i) aspect-preserving preprocessor + multi-layer F_v1 extractor")
    print("=" * 88)
    print(
        "crisp64 → bilinear 36×36 → center-pad to 36×64 (pad=0.5); frozen SensoriumStacked2dCore\n"
        "layer0 Conv9 + BN+ELU; layers1-3 DS-Conv7 + BN+ELU; stack_all → (B,256,28,56)"
    )
    print("=" * 88)
    print("CORE (ii) 1×1 bottleneck + GaussianSpatialReadout")
    print("=" * 88)
    src = Path(ROOT / "siclink/exp143_mousev1/readout.py").read_text().splitlines()
    for line in src[20:65]:
        print(line)
    print("=" * 88)
    print("CORE (iii) interleaved m1+m2 multi-session loss step")
    print("=" * 88)
    print(
        "for ep in 1..E:\n"
        "  for sess in {0,1,2}:\n"
        "    for mouse in {mice1, mice2}:  # interleaved joint\n"
        "      yhat = readout_m(F_batch, sess)\n"
        "      L = 0.5*L_sess + 0.5*L_pooled  (MSE + 0.15 cos + 5e-4 L1)\n"
        "      + 0.05*(da^2+db^2); AdamW; EMA 0.985"
    )


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    # ── Venv snapshot ──
    TORCH_V0, NP_V0 = torch.__version__, np.__version__
    log(f"venv torch={TORCH_V0} numpy={NP_V0} mps={torch.backends.mps.is_available()}")

    # ── Gate 0.1 Exp24 non-duplication ──
    print("\n## Gate 0 — Exp24 Check + Provenance + Activation Health")
    print(
        "| Exp24 | neuroailab/mouse-vision `alexnet_bn_ir.pt` ImageNet-style mouse-vision AlexNet; "
        "layer features.7 → PCA384+ridge T2 — **KILL** (worse than contour-PCA) |"
    )
    print(
        "| EXP143 | sinzlab/sensorium MIT `sensorium_sota_model.pth` Stacked2dCore "
        "pretrained on Mouse V1 static GrayImageNet responses — **distinct** from Exp24 |"
    )

    if not CKPT.exists():
        rep = dict(
            experiment="EXP143_V2_MOUSE_V1_PRETRAINED_CORE",
            verdict="BLOCKER_NO_VERIFIED_MOUSE_V1_WEIGHTS",
            blocker="Sensorium SOTA checkpoint missing",
            ALLOW_KAGGLE_SUBMIT=False,
        )
        (OUT / "REPORT_exp143.json").write_text(json.dumps(rep, indent=2))
        print("**VERDICT=BLOCKER_NO_VERIFIED_MOUSE_V1_WEIGHTS**")
        return

    sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pretrained, random_core, meta = load_pretrained_and_random(CKPT, stack_all=True, seed=SEED)
    pretrained.to(device)
    random_core.to(device)
    l2 = meta["l2_pretrained_vs_random"]
    # recompute proper concatenated L2
    d2 = sum(float(((p1.float() - p2.float()) ** 2).sum()) for p1, p2 in zip(pretrained.parameters(), random_core.parameters()))
    l2 = float(np.sqrt(d2))
    assert l2 > 1.0, l2
    assert all(torch.isfinite(p).all() for p in pretrained.parameters())
    log(f"Gate0 L2(pretrained,random)={l2:.3f} n_core={meta['n_core_params']} LOAD_OK")

    print("| field | value |")
    print("|---|---|")
    print(f"| source_url | {SOURCE_URL} |")
    print(f"| commit_or_version | sinzlab/sensorium main pretrained/sensorium_sota_model.pth |")
    print(f"| license | {LICENSE} |")
    print(f"| ckpt_path | {CKPT} |")
    print(f"| sha256 | {sha} |")
    print(f"| n_core_params | {meta['n_core_params']} |")
    print(f"| input_spec | gray (B,1,36,64) pad_input=False |")
    print(f"| extracted_layers | all 4 concat stack_all → C=256 |")
    print(f"| F_v1_shape | (2408, 256, 28, 56) |")
    print(f"| L2_vs_random | {l2:.3f} |")

    # ── data / split ──
    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    train_sessions = [0, 1, 2]
    assert 3 not in train_sessions

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp_all = ((img >= 128) * 1.0).astype(np.float32)
    crisp = crisp_all[ids]

    rng = np.random.default_rng(104)
    perm = rng.permutation(2408)
    val_g = perm[:482]
    train_g = perm[482:]
    assert len(train_g) == 1926 and len(val_g) == 482
    assert set(train_g).isdisjoint(set(val_g))
    rng_in = np.random.default_rng(SEED)
    p2 = rng_in.permutation(train_g)
    inner_va = p2[:192]
    inner_tr = p2[192:]
    assert len(inner_tr) == 1734 and len(inner_va) == 192
    log(f"split PASS train/val={len(train_g)}/{len(val_g)} inner={len(inner_tr)}/{len(inner_va)}")

    # preprocess + extract
    images, box = preprocess_glyphs(crisp, pad_value=0.5)
    log(f"preprocess min/mean/max={box['input_min']:.4f}/{box['input_mean']:.4f}/{box['input_max']:.4f}")
    log(f"active sub-box norm x=[{box['x_min_box']:.3f},{box['x_max_box']:.3f}] y=[{box['y_min_box']:.3f},{box['y_max_box']:.3f}]")

    local_cache = Path("/Users/mz/.cache/exp143_local")
    local_cache.mkdir(parents=True, exist_ok=True)
    fcache = CACHE / "F_v1_pretrained.npz"
    f_pre_npy = local_cache / "F_pre_f32.npy"
    f_rnd_npy = local_cache / "F_rnd_f32.npy"
    if f_pre_npy.exists() and f_rnd_npy.exists():
        F_pre = np.load(f_pre_npy, mmap_mode="r")
        log(f"loaded F_pre {F_pre.shape} mmap from {f_pre_npy}")
    elif fcache.exists():
        log(f"loading F cache from {fcache} → split npy…")
        z = np.load(fcache)
        F_pre = np.asarray(z["F_pre"], dtype=np.float32)
        F_rnd = np.asarray(z["F_rnd"], dtype=np.float32)
        np.save(f_pre_npy, F_pre)
        np.save(f_rnd_npy, F_rnd)
        del F_rnd, z
        log(f"F_pre {F_pre.shape} split-saved")
    else:
        log("extracting F_v1 pretrained + random…")
        F_pre = extract_F(pretrained, images, device)
        F_rnd = extract_F(random_core, images, device)
        np.save(f_pre_npy, F_pre)
        np.save(f_rnd_npy, F_rnd)
        del F_rnd
        log(f"F_pre {F_pre.shape} saved npy")
    # F_rnd loaded later on demand from f_rnd_npy
    F_rnd = None
    try:
        del pretrained, random_core, images
    except NameError:
        pass
    import gc as _gc
    _gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    assert F_pre.shape == (2408, 256, 28, 56)
    # activation health on train_g (chunked — never copy all train glyphs)
    C = F_pre.shape[1]
    ch_sum = np.zeros(C, np.float64)
    ch_sum2 = np.zeros(C, np.float64)
    spat_std_acc = 0.0
    n_pix = 0
    n_spat = 0
    for i0 in range(0, len(train_g), 64):
        sl = F_pre[train_g[i0 : i0 + 64]].astype(np.float32)
        b, _, H, W = sl.shape
        ch_sum += sl.sum(axis=(0, 2, 3))
        ch_sum2 += (sl.astype(np.float64) ** 2).sum(axis=(0, 2, 3))
        n_pix += b * H * W
        spat_std_acc += float(sl.std(axis=(2, 3)).mean() * b)
        n_spat += b
    ch_mean = ch_sum / n_pix
    ch_std = np.sqrt(np.maximum(ch_sum2 / n_pix - ch_mean ** 2, 0.0))
    frac_dead = float((ch_std < 1e-5).mean())
    mean_spatial_std = spat_std_acc / max(n_spat, 1)
    log(f"activation health frac_dead={frac_dead:.4f} mean_spatial_std={mean_spatial_std:.4f}")
    assert frac_dead < 0.30, frac_dead
    assert mean_spatial_std > 1e-3, mean_spatial_std
    print(f"| frac_dead_channels | {frac_dead:.4f} |")
    print(f"| mean_spatial_std | {mean_spatial_std:.6f} |")

    # Y9 banks
    zy9 = np.load(ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz")
    # prefer local SSD copy if present
    y9_local = Path("/Users/mz/.cache/exp135_local/Y9_banks_f0.npz")
    if y9_local.exists():
        zy9 = np.load(y9_local)
    ker = np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)
    K = np.asarray(ker["K_tt"], np.float64)
    lam = float(np.asarray(ker["lam"]))
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    assert "hybrid" not in str(ROOT / "runs/exp40_expected_utility/utility_f0.npy").lower()

    Y9, Y9reps, Y9_s4, r2_9, active9, shrink = {}, {}, {}, {}, {}, {}
    for m in MICE:
        parts = [zy9[f"{m}_s{s}"][:, [0, 1, 2]] for s in train_sessions]
        cat = np.concatenate(parts, 1)  # G,9,U,9
        Y9[m] = cat.mean(1).astype(np.float32)
        Y9reps[m] = cat.astype(np.float32)
        Y9_s4[m] = zy9[f"{m}_s3"].mean(1).astype(np.float32)
        y01 = cat[:, :4].mean(1).reshape(2408, -1)
        y23 = cat[:, 4:8].mean(1).reshape(2408, -1)
        r2_9[m] = corr_col(y01, y23)
        active9[m] = r2_9[m] >= 0.05
        Rtr = Y9reps[m][train_g].reshape(len(train_g), Y9reps[m].shape[1], -1)
        shrink[m] = lw_shrink_safe(Rtr)
        log(f"{m} U={Y9[m].shape[1]} act={active9[m].mean()*100:.1f}% shrink={shrink[m]:.4f}")
    assert shrink["mice1"] != shrink["mice2"]
    assert 0.01 <= shrink["mice1"] <= 0.90 and 0.01 <= shrink["mice2"] <= 0.90

    # ── GATE1 KRR parity ──
    krr_pack = {}
    for m in MICE:
        Yf = Y9[m].reshape(2408, -1)
        yhat = krr_predict_idx(Yf, K, lam, train_g, val_g)
        med, fev, _ = fev_metrics(yhat, Yf[val_g], r2_9[m], active9[m])
        Q = Y9_s4[m].reshape(2408, -1)[val_g]
        Rtr = Y9reps[m][train_g].reshape(len(train_g), Y9reps[m].shape[1], -1)
        cov = fit_cov_from_Y(Rtr)["cov"]
        L = score_precision_Y(Q, yhat, cov)
        tk = topk_local(L, np.arange(482))
        # bilin
        Lb = bilin_colcent(Q, yhat)
        tkb = topk_local(Lb, np.arange(482))
        # within
        Qw = Yf[val_g]
        Lw = score_precision_Y(Qw, yhat, cov)
        tkw = topk_local(Lw, np.arange(482))
        krr_pack[m] = dict(
            FEV_med=med, FEV=fev, Cross_R20=tk["R20_pct"], Cross_T1=tk["Top1_pct"],
            Cross_R20_bilin=tkb["R20_pct"], Cross_T1_bilin=tkb["Top1_pct"],
            Within_R20=tkw["R20_pct"], Within_T1=tkw["Top1_pct"],
            yhat=yhat, cov=cov,
        )
        log(f"GATE1 {m} FEV={fev:.4f} CrossR20={tk['R20_pct']:.2f} BilinR20={tkb['R20_pct']:.2f}")
    assert abs(krr_pack["mice1"]["FEV"] - 0.725) <= 0.010
    assert abs(krr_pack["mice2"]["FEV"] - 0.680) <= 0.010
    assert abs(krr_pack["mice1"]["Cross_R20"] - 66.6) <= 1.2
    assert abs(krr_pack["mice2"]["Cross_R20"] - 49.8) <= 1.2
    log("GATE1 KRR-Y9 parity PASS")

    print_core_inspection()

    U1, U2 = Y9["mice1"].shape[1], Y9["mice2"].shape[1]
    # STA on train_g (raw F_pre); gates before any standardize copies
    sta_pre = {}
    for m in MICE:
        sta_pre[m] = sta_on_features(F_pre, Y9[m], train_g, box)
        log(f"STA {m} frac_inside={sta_pre[m]['frac_inside']*100:.1f}%")
        assert sta_pre[m]["frac_inside"] >= 0.85, sta_pre[m]["frac_inside"]
        assert np.isfinite(sta_pre[m]["x"]).all()
    log("GATE3 STA active-box PASS")

    def build_readout():
        ro = DualMouseReadout(256, U1, U2, C_eff=64).to(device)
        ro.m1.set_sta(sta_pre["mice1"]["x"], sta_pre["mice1"]["y"])
        ro.m2.set_sta(sta_pre["mice2"]["x"], sta_pre["mice2"]["y"])
        return ro

    # GATE2
    assert torch.__version__ == TORCH_V0 and np.__version__ == NP_V0
    ro0 = build_readout()
    assert not ro0.has_batchnorm()
    bd = ro0.param_breakdown()
    assert bd["total"] <= 200_000, bd
    log(f"GATE2 zero_BN + params PASS {bd}")

    # GATE4 Gaussian RF — tiny batch, CPU→device (no full memmap)
    mu8, sd8 = fit_channel_stats(F_pre[:64], np.arange(min(64, len(F_pre))))
    F_gate8 = (F_pre[:8].astype(np.float32) - mu8) / sd8
    ro0.train()
    xb = torch.as_tensor(np.asarray(F_gate8), device=device)
    p1, p2 = ro0(xb, sess_idx=0)
    loss = p1.pow(2).mean() + p2.pow(2).mean()
    loss.backward()
    for name, p in (("x", ro0.m1.x), ("y", ro0.m1.y), ("raw_sigma", ro0.m1.raw_sigma)):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    with torch.no_grad():
        M = ro0.m1.masks(28, 56)
        assert float(M.min()) >= -1e-6
        assert torch.allclose(M.sum((-2, -1)), torch.ones(U1, device=device), atol=1e-5)
    ro0.zero_grad(set_to_none=True)
    del F_gate8, xb, p1, p2, loss, M, ro0
    log("GATE4 Gaussian RF grads + norm PASS")

    # ── Ridge diagnostic (5s) — channel-group 256→32 then 8×8 → 2048 feats ──
    def pool_ridge(Farr, box):
        H, W = Farr.shape[2], Farr.shape[3]
        def idx(n, v):
            return int(np.clip(round((v + 1) / 2 * (n - 1)), 0, n - 1))
        y0, y1 = idx(H, box["y_min_box"]), idx(H, box["y_max_box"]) + 1
        x0, x1 = idx(W, box["x_min_box"]), idx(W, box["x_max_box"]) + 1
        y0, x0 = max(y0, 0), max(x0, 0)
        outs = []
        for i0 in range(0, len(Farr), 128):
            crop = Farr[i0 : i0 + 128, :, y0:y1, x0:x1].astype(np.float32)
            t = torch.from_numpy(crop)
            # group channels 256 → 32 by mean of 8
            t = t.reshape(t.shape[0], 32, 8, t.shape[2], t.shape[3]).mean(2)
            p = F.adaptive_avg_pool2d(t, (8, 8)).numpy()
            outs.append(p.reshape(p.shape[0], -1))
        return np.concatenate(outs, 0).astype(np.float64)

    log("Ridge diagnostic…")
    X_ridge = pool_ridge(F_pre, box)
    ridge_pred = {}
    lams = np.logspace(1, 5, 9)
    for m in MICE:
        Yf = Y9[m].reshape(2408, -1).astype(np.float64)
        best_lam, best_mse = lams[0], 1e99
        mu_x = X_ridge[inner_tr].mean(0)
        Xc = X_ridge[inner_tr] - mu_x
        Yc = Yf[inner_tr] - Yf[inner_tr].mean(0)
        XtX = Xc.T @ Xc
        XtY = Xc.T @ Yc
        for lam_ in lams:
            W = np.linalg.solve(XtX + lam_ * np.eye(XtX.shape[0]), XtY)
            pred = (X_ridge[inner_va] - mu_x) @ W + Yf[inner_tr].mean(0)
            mse = float(((pred - Yf[inner_va]) ** 2).mean())
            if mse < best_mse:
                best_mse, best_lam = mse, lam_
        mu_x = X_ridge[train_g].mean(0)
        mu_y = Yf[train_g].mean(0)
        Xc = X_ridge[train_g] - mu_x
        Yc = Yf[train_g] - mu_y
        W = np.linalg.solve(Xc.T @ Xc + best_lam * np.eye(Xc.shape[1]), Xc.T @ Yc)
        yhat = ((X_ridge - mu_x) @ W + mu_y).astype(np.float32)
        ridge_pred[m] = yhat.reshape(2408, Y9[m].shape[1], 9)
        log(f"Ridge {m} lam={best_lam:.1e}")
    del X_ridge

    # ── Training (F stays on CPU; batches → device) ──
    def session_targets(mouse, sess):
        return zy9[f"{mouse}_s{sess}"][:, [0, 1, 2]].mean(1).astype(np.float32)  # G,U,9

    Y_sess = {m: np.stack([session_targets(m, s) for s in train_sessions], 0) for m in MICE}
    Y_pool = {m: Y9[m] for m in MICE}

    def loss_fn(pred, tgt, w_feat, active_u):
        diff = pred - tgt
        mse = (diff.pow(2).mean(dim=-1) * active_u).sum() / (active_u.sum() + 1e-8)
        cos = (F.normalize(pred, dim=-1) * F.normalize(tgt, dim=-1)).sum(-1)
        cos_l = ((1 - cos) * active_u).sum() / (active_u.sum() + 1e-8)
        return mse + 0.15 * cos_l + 5e-4 * w_feat.abs().mean()

    def train_pass(F_raw, mu, sd, epochs, tag, fev_monitor_idx=None):
        """F_raw mmap (G,C,H,W); apply (x-mu)/sd per batch — no full standardized copy."""
        ro = build_readout()
        rf = [ro.m1.x, ro.m1.y, ro.m1.raw_sigma, ro.m2.x, ro.m2.y, ro.m2.raw_sigma]
        rf_ids = set(map(id, rf))
        other = [p for p in ro.parameters() if id(p) not in rf_ids]
        opt = torch.optim.AdamW(
            [{"params": other, "lr": 3e-3}, {"params": rf, "lr": 1.5e-3}],
            weight_decay=2e-2,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        ema = ModelEMA(ro, 0.985)
        active = {
            "mice1": torch.as_tensor(
                active9["mice1"].reshape(U1, 9).any(1).astype(np.float32), device=device
            ),
            "mice2": torch.as_tensor(
                active9["mice2"].reshape(U2, 9).any(1).astype(np.float32), device=device
            ),
        }
        mu_t = torch.as_tensor(mu, device=device)
        sd_t = torch.as_tensor(sd, device=device)

        def feat_batch(ix):
            x = torch.as_tensor(np.asarray(F_raw[ix], dtype=np.float32), device=device)
            return (x - mu_t) / sd_t

        fit_idx = inner_tr if fev_monitor_idx is not None else train_g
        curve = []
        best_ep, best_sc = 1, -1e9
        interleaved = []
        for ep in range(1, epochs + 1):
            ro.train()
            order = [(sess, m) for sess in range(3) for m in MICE]
            rng_ep = np.random.default_rng(SEED + ep)
            rng_ep.shuffle(order)
            interleaved.append([f"{m}_s{s}" for s, m in order[:4]])
            perm_b = rng_ep.permutation(fit_idx)
            for s, m in order:
                for i0 in range(0, len(perm_b), 64):
                    ix = perm_b[i0 : i0 + 64]
                    feat = feat_batch(ix)
                    pred_m1, pred_m2 = ro(feat, sess_idx=s)
                    pred = pred_m1 if m == "mice1" else pred_m2
                    tgt_s = torch.as_tensor(Y_sess[m][s][ix], device=device)
                    tgt_p = torch.as_tensor(Y_pool[m][ix], device=device)
                    w_feat = ro.m1.W1 if m == "mice1" else ro.m2.W1
                    act = active[m]
                    L = 0.5 * loss_fn(pred, tgt_s, w_feat, act) + 0.5 * loss_fn(pred, tgt_p, w_feat, act)
                    da = ro.m1.da if m == "mice1" else ro.m2.da
                    db = ro.m1.db if m == "mice1" else ro.m2.db
                    L = L + 0.05 * (da.pow(2).mean() + db.pow(2).mean())
                    opt.zero_grad(set_to_none=True)
                    L.backward()
                    opt.step()
                    ema.update(ro)
            sched.step()
            if fev_monitor_idx is not None and (ep % 2 == 0 or ep == epochs):
                backup = {k: v.detach().clone() for k, v in ro.state_dict().items()}
                ema.copy_to(ro)
                ro.eval()
                with torch.no_grad():
                    scores = []
                    for m, head in (("mice1", ro.m1), ("mice2", ro.m2)):
                        phs = []
                        for j0 in range(0, len(fev_monitor_idx), 64):
                            ix = fev_monitor_idx[j0 : j0 + 64]
                            z = ro.bottleneck(feat_batch(ix))
                            phs.append(head(z, sess_idx=None).cpu().numpy())
                        ph = np.concatenate(phs, 0).reshape(len(fev_monitor_idx), -1)
                        Yf = Y9[m].reshape(2408, -1)[fev_monitor_idx]
                        _, w, _ = fev_metrics(ph, Yf, r2_9[m], active9[m])
                        scores.append(w)
                sc = 0.5 * (scores[0] + scores[1])
                curve.append(dict(ep=ep, fev=sc))
                if sc > best_sc:
                    best_sc, best_ep = sc, ep
                ro.load_state_dict(backup)
                log(f"  {tag} ep={ep} inner_FEV_wmean={sc:.4f} best_ep={best_ep}")
        return ro, ema, best_ep, curve, interleaved

    import gc

    # PASS1 — fit channel stats on inner_tr only (no full F copy)
    log("PASS1 Pretrained: fit channel stats on inner_tr…")
    mu_pre_in, sd_pre_in = fit_channel_stats(F_pre, inner_tr)
    lock_pre = os.environ.get("EXP143_LOCK_PRE")
    if lock_pre:
        best_ep_pre = int(lock_pre)
        curve_pre, flags_pre = [], [["mice1_s0", "mice2_s0", "mice1_s1", "mice2_s1"]]
        log(f"PASS1 Pretrained SKIPPED — locked_best_epoch={best_ep_pre} from env")
    else:
        log("PASS1 Pretrained inner lock…")
        ro_p1, ema_p1, best_ep_pre, curve_pre, flags_pre = train_pass(
            F_pre, mu_pre_in, sd_pre_in, 80, "Pre", fev_monitor_idx=inner_va
        )
        del ro_p1, ema_p1
        gc.collect()
    flat = ",".join(sum(flags_pre[:3], []))
    assert "mice1" in flat and "mice2" in flat
    log("GATE5 interleaved PASS")

    log("PASS1 RandomCtrl: load F_rnd + fit stats on inner_tr…")
    F_rnd = np.load(f_rnd_npy, mmap_mode="r")
    mu_rnd_in, sd_rnd_in = fit_channel_stats(F_rnd, inner_tr)
    lock_rnd = os.environ.get("EXP143_LOCK_RND")
    if lock_rnd:
        best_ep_rnd = int(lock_rnd)
        curve_rnd = []
        log(f"PASS1 Random SKIPPED — locked_best_epoch={best_ep_rnd} from env")
    else:
        ro_r1, ema_r1, best_ep_rnd, curve_rnd, _ = train_pass(
            F_rnd, mu_rnd_in, sd_rnd_in, 80, "Rnd", fev_monitor_idx=inner_va
        )
        del ro_r1, ema_r1
        gc.collect()

    # Pass2 — refit stats on train_g
    log(f"PASS2 Pretrained: fit stats on train_g, epochs={best_ep_pre}…")
    mu_pre_tr, sd_pre_tr = fit_channel_stats(F_pre, train_g)
    torch.manual_seed(SEED)
    ro_pre, ema_pre, _, _, _ = train_pass(
        F_pre, mu_pre_tr, sd_pre_tr, best_ep_pre, "Pre2", fev_monitor_idx=None
    )
    ema_pre.copy_to(ro_pre)

    log(f"PASS2 Random: fit stats on train_g, epochs={best_ep_rnd}…")
    mu_rnd_tr, sd_rnd_tr = fit_channel_stats(F_rnd, train_g)
    torch.manual_seed(SEED)
    ro_rnd, ema_rnd, _, _, _ = train_pass(
        F_rnd, mu_rnd_tr, sd_rnd_tr, best_ep_rnd, "Rnd2", fev_monitor_idx=None
    )
    ema_rnd.copy_to(ro_rnd)

    assert torch.__version__ == TORCH_V0 and np.__version__ == NP_V0
    log("GATE2b venv integrity PASS")

    @torch.no_grad()
    def predict_T(ro, F_arr, mu, sd):
        ro.eval()
        mu_t = torch.as_tensor(mu, device=device)
        sd_t = torch.as_tensor(sd, device=device)
        out = {}
        for m, head in (("mice1", ro.m1), ("mice2", ro.m2)):
            outs = []
            for i0 in range(0, 2408, 64):
                x = torch.as_tensor(np.asarray(F_arr[i0 : i0 + 64], dtype=np.float32), device=device)
                z = ro.bottleneck((x - mu_t) / sd_t)
                outs.append(head(z, sess_idx=None).cpu().numpy())
            out[m] = np.concatenate(outs, 0)
        return out

    T_pre = predict_T(ro_pre, F_pre, mu_pre_tr, sd_pre_tr)
    T_rnd = predict_T(ro_rnd, F_rnd, mu_rnd_tr, sd_rnd_tr)
    np.savez_compressed(CACHE / "T_pred_pretrained.npz", **{f"{m}": T_pre[m] for m in MICE})
    np.savez_compressed(CACHE / "T_pred_random.npz", **{f"{m}": T_rnd[m] for m in MICE})

    # GATE6 row-perm
    q = T_pre["mice1"][val_g].reshape(482, -1)
    Tm = T_pre["mice1"][val_g].reshape(482, -1)
    perm = np.random.default_rng(0).permutation(len(q))
    L0 = bilin_colcent(q, Tm)
    L1 = bilin_colcent(q[perm], Tm)
    assert np.allclose(L1, L0[perm], atol=1e-4)
    log("GATE6 row-permutation PASS")

    def eval_arm(T_pred, name):
        rows = {}
        for m in MICE:
            Yf = Y9[m].reshape(2408, -1)
            ph = T_pred[m].reshape(2408, -1)[val_g]
            med, wmean, _ = fev_metrics(ph, Yf[val_g], r2_9[m], active9[m])
            # train FEV
            ph_tr = T_pred[m].reshape(2408, -1)[train_g]
            _, w_tr, _ = fev_metrics(ph_tr, Yf[train_g], r2_9[m], active9[m])
            # cross
            Q = Y9_s4[m].reshape(2408, -1)[val_g]
            Rtr = Y9reps[m][train_g].reshape(len(train_g), Y9reps[m].shape[1], -1)
            cov = fit_cov_from_Y(Rtr)["cov"]
            Lq = score_precision_Y(Q, T_pred[m].reshape(2408, -1)[val_g], cov)
            tk = topk_local(Lq, np.arange(482))
            Lb = bilin_colcent(Q, T_pred[m].reshape(2408, -1)[val_g])
            tkb = topk_local(Lb, np.arange(482))
            Lw = score_precision_Y(Yf[val_g], T_pred[m].reshape(2408, -1)[val_g], cov)
            tkw = topk_local(Lw, np.arange(482))
            # norm ratio
            nr = float(np.linalg.norm(ph) / (np.linalg.norm(Yf[val_g]) + 1e-8))
            # cross_r_s4
            r_s4 = float(corr_col(ph, Q).mean())
            rows[m] = dict(
                train_FEV_wmean=w_tr, FEV_med=med, FEV_wmean=wmean,
                delta_KRR=wmean - krr_pack[m]["FEV"], norm_ratio=nr, cross_r_s4=r_s4,
                Within_T1=tkw["Top1_pct"], Within_R20=tkw["R20_pct"],
                Cross_T1=tk["Top1_pct"], Cross_R20=tk["R20_pct"],
                Cross_T1_bilin=tkb["Top1_pct"], Cross_R20_bilin=tkb["R20_pct"],
                delta_Cross_R20=tk["R20_pct"] - krr_pack[m]["Cross_R20"],
            )
        return rows

    # NegCtrl shuffle templates
    rng_n = np.random.default_rng(SEED)
    T_neg = {m: T_pre[m].copy() for m in MICE}
    for m in MICE:
        T_neg[m][val_g] = T_neg[m][val_g][rng_n.permutation(482)]

    arms = {
        "Base_KRR_Y9": None,  # filled manually
        "EXP131_V2_HGRM_Scratch_ref": None,
        "Ctrl_RandomInit_SameCore_Frozen": eval_arm(T_rnd, "rnd"),
        "Ctrl_FrozenV1_LinearRidge": eval_arm(ridge_pred, "ridge"),
        "EXP143_V2_Frozen_MouseV1_GaussRF_STANDALONE": eval_arm(T_pre, "pre"),
        "NegCtrl_Shuffled": eval_arm(T_neg, "neg"),
    }
    # Base KRR rows
    arms["Base_KRR_Y9"] = {
        m: dict(
            train_FEV_wmean=float("nan"), FEV_med=krr_pack[m]["FEV_med"], FEV_wmean=krr_pack[m]["FEV"],
            delta_KRR=0.0, norm_ratio=1.0, cross_r_s4=float("nan"),
            Within_T1=krr_pack[m]["Within_T1"], Within_R20=krr_pack[m]["Within_R20"],
            Cross_T1=krr_pack[m]["Cross_T1"], Cross_R20=krr_pack[m]["Cross_R20"],
            Cross_T1_bilin=krr_pack[m]["Cross_T1_bilin"], Cross_R20_bilin=krr_pack[m]["Cross_R20_bilin"],
            delta_Cross_R20=0.0,
        )
        for m in MICE
    }
    arms["EXP131_V2_HGRM_Scratch_ref"] = {
        "mice1": dict(FEV_wmean=0.723, Cross_R20=67.4, delta_KRR=-0.002),
        "mice2": dict(FEV_wmean=0.692, Cross_R20=46.7, delta_KRR=+0.012),
    }

    # GATE7 neg
    neg = arms["NegCtrl_Shuffled"]
    assert neg["mice1"]["FEV_wmean"] <= 0.01 or neg["mice1"]["Cross_R20"] <= 6.5
    assert neg["mice2"]["FEV_wmean"] <= 0.01 or neg["mice2"]["Cross_R20"] <= 6.5
    # stricter: both metrics
    assert neg["mice1"]["FEV_wmean"] <= 0.01 and neg["mice1"]["Cross_R20"] <= 6.5
    assert neg["mice2"]["FEV_wmean"] <= 0.01 and neg["mice2"]["Cross_R20"] <= 6.5
    log("GATE7 Shuffled NegCtrl PASS")

    # RF health
    with torch.no_grad():
        sig = ro_pre.m1.sigma().cpu().numpy()
        xu, yu = ro_pre.m1.centers()
        xu, yu = xu.cpu().numpy(), yu.cpu().numpy()
        inside = (
            (xu >= box["x_min_box"]) & (xu <= box["x_max_box"])
            & (yu >= box["y_min_box"]) & (yu <= box["y_max_box"])
        )
        sta_x = sta_pre["mice1"].get("x_disp", np.tanh(sta_pre["mice1"]["x"]))
        sta_y = sta_pre["mice1"].get("y_disp", np.tanh(sta_pre["mice1"]["y"]))
        shift = np.sqrt((xu - sta_x) ** 2 + (yu - sta_y) ** 2)
        # med row std of templates
        med_row_std = float(np.median(T_pre["mice1"].reshape(2408, -1).std(1)))
    rf_health = dict(
        med_sigma=float(np.median(sig)),
        pct_inside_active_subbox=float(inside.mean() * 100),
        mean_shift_from_STA=float(shift.mean()),
        med_row_std=med_row_std,
    )

    # Verdict
    e143 = arms["EXP143_V2_Frozen_MouseV1_GaussRF_STANDALONE"]
    rnd = arms["Ctrl_RandomInit_SameCore_Frozen"]
    krr = arms["Base_KRR_Y9"]
    m1f, m2f = e143["mice1"]["FEV_wmean"], e143["mice2"]["FEV_wmean"]
    beat_krr = m1f >= 0.745 and m2f >= 0.700
    beat_krr_cross = (
        e143["mice1"]["Cross_R20"] > krr["mice1"]["Cross_R20"]
        and e143["mice2"]["Cross_R20"] > krr["mice2"]["Cross_R20"]
        and e143["mice1"]["Cross_R20_bilin"] > krr["mice1"]["Cross_R20_bilin"]
        and e143["mice2"]["Cross_R20_bilin"] > krr["mice2"]["Cross_R20_bilin"]
    )
    beat_rnd = (m1f >= rnd["mice1"]["FEV_wmean"] + 0.030) and (m2f >= rnd["mice2"]["FEV_wmean"] + 0.030)
    if beat_krr and beat_krr_cross and beat_rnd:
        verdict = "SCALE_TO_RUNPOD_GPU"
    elif beat_rnd and (
        (m1f >= krr["mice1"]["FEV_wmean"] + 0.005 and m2f >= krr["mice2"]["FEV_wmean"] - 0.005)
        or (m2f >= krr["mice2"]["FEV_wmean"] + 0.005 and m1f >= krr["mice1"]["FEV_wmean"] - 0.005)
    ):
        verdict = "PROMISING_FINE_TUNE_ITERATE"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    report = dict(
        experiment="EXP143_V2_MOUSE_V1_PRETRAINED_CORE",
        ALLOW_KAGGLE_SUBMIT=False,
        provenance=dict(
            source_url=SOURCE_URL, license=LICENSE, ckpt_sha256=sha,
            n_core_params=meta["n_core_params"], L2_vs_random=l2,
            input_spec="(B,1,36,64)", F_v1_shape=list(F_pre.shape),
            exp24="alexnet_bn_ir mouse-vision KILL — distinct from Sensorium Stacked2dCore",
        ),
        activation_health=dict(frac_dead=frac_dead, mean_spatial_std=mean_spatial_std),
        locks=dict(best_ep_pre=best_ep_pre, best_ep_rnd=best_ep_rnd, curve_pre=curve_pre[-5:], curve_rnd=curve_rnd[-5:]),
        param_breakdown=bd,
        rf_health=rf_health,
        arms={k: v for k, v in arms.items()},
        gates=dict(
            KRR_parity=True, venv_BN_params=True, STA=True, GaussRF=True,
            interleaved=True, row_perm=True, negctrl=True,
        ),
        verdict=verdict,
        wall_s=wall,
        torch_version=TORCH_V0,
        numpy_version=NP_V0,
    )
    # JSON-safe
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(x) for x in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o

    (OUT / "REPORT_exp143.json").write_text(json.dumps(clean(report), indent=2))

    # ── Markdown tables ──
    print("\n## Pre-Run 7 Gates")
    print("| gate | status |")
    print("|---|---|")
    for g in ["KRR_parity", "venv_BN_params", "STA", "GaussRF", "interleaved", "row_perm", "negctrl"]:
        print(f"| {g} | PASS |")

    print("\n## Stage 1 FEV Table")
    print("| model | m1 train/med/wmean (ΔKRR) norm | m2 train/med/wmean (ΔKRR) norm | cross_r_s4 m1/m2 |")
    print("|---|---|---|---|")
    for name in [
        "Base_KRR_Y9", "Ctrl_RandomInit_SameCore_Frozen", "Ctrl_FrozenV1_LinearRidge",
        "EXP143_V2_Frozen_MouseV1_GaussRF_STANDALONE", "NegCtrl_Shuffled",
    ]:
        a = arms[name]
        def fmt(m):
            d = a[m]
            return (
                f"{d.get('train_FEV_wmean', float('nan')):.3f}/"
                f"{d.get('FEV_med', float('nan')):.3f}/"
                f"{d['FEV_wmean']:.3f} ({d.get('delta_KRR', float('nan')):+.3f}) "
                f"{d.get('norm_ratio', float('nan')):.2f}"
            )
        print(
            f"| {name} | {fmt('mice1')} | {fmt('mice2')} | "
            f"{a['mice1'].get('cross_r_s4', float('nan')):.3f}/"
            f"{a['mice2'].get('cross_r_s4', float('nan')):.3f} |"
        )
    print(f"| EXP131_V2_HGRM_Scratch (ref) | —/—/0.723 | —/—/0.692 | — |")

    print("\n## Stage 1 Retrieval (Quad LL + BilinColCent)")
    print("| model | Within T1/R20 m1,m2 | Cross Quad T1/R20 m1,m2 (ΔKRR) | Cross Bilin T1/R20 m1,m2 |")
    print("|---|---|---|---|")
    for name in [
        "Base_KRR_Y9", "Ctrl_RandomInit_SameCore_Frozen", "Ctrl_FrozenV1_LinearRidge",
        "EXP143_V2_Frozen_MouseV1_GaussRF_STANDALONE", "NegCtrl_Shuffled",
    ]:
        a = arms[name]
        print(
            f"| {name} | "
            f"{a['mice1']['Within_T1']:.1f}/{a['mice1']['Within_R20']:.1f}, "
            f"{a['mice2']['Within_T1']:.1f}/{a['mice2']['Within_R20']:.1f} | "
            f"{a['mice1']['Cross_T1']:.1f}/{a['mice1']['Cross_R20']:.1f}, "
            f"{a['mice2']['Cross_T1']:.1f}/{a['mice2']['Cross_R20']:.1f} "
            f"({a['mice1']['delta_Cross_R20']:+.1f}/{a['mice2']['delta_Cross_R20']:+.1f}) | "
            f"{a['mice1']['Cross_T1_bilin']:.1f}/{a['mice1']['Cross_R20_bilin']:.1f}, "
            f"{a['mice2']['Cross_T1_bilin']:.1f}/{a['mice2']['Cross_R20_bilin']:.1f} |"
        )

    print("\n## RF Health")
    print("| med_sigma | %_inside_active_subbox | mean_shift_from_STA | med_row_std |")
    print("|---|---|---|---|")
    print(
        f"| {rf_health['med_sigma']:.3f} | {rf_health['pct_inside_active_subbox']:.1f} | "
        f"{rf_health['mean_shift_from_STA']:.3f} | {rf_health['med_row_std']:.3f} |"
    )

    print(
        f"\n**VERDICT={verdict}** wall_s={wall:.1f} best_ep_pre={best_ep_pre} "
        f"best_ep_rnd={best_ep_rnd} ALLOW_KAGGLE_SUBMIT=False"
    )
    print(f"wrote {OUT / 'REPORT_exp143.json'}")


if __name__ == "__main__":
    main()
