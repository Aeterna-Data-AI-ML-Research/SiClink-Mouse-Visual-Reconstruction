#!/usr/bin/env python3
"""exp11 R1-B/D: Multiscale oriented Gabor banks + RRR → Val-S1 (Fold-0 full).

Predict OCF-aligned filter responses from spikes; retrieve glyphs / fuse with closed-set MBR.
Inductive. Gate: Δ≥+0.50 vs prepare_Zi soft_mbr base on both mice → then Fold-1.
ALLOW_KAGGLE_SUBMIT=False. CPU. No packaging / no submissions/.
"""
from __future__ import annotations

import json
import os
import sys
time_mod = __import__("time")
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    PYTHONUNBUFFERED="1",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy import ndimage

from siclink.autoresearch.closed_set_cv import (
    CACHE,
    blend,
    explode,
    load_raw,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import (
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp11_r1bd_gabor_rrr_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
# OCF-aligned orientations; σ-like spatial frequencies
THETAS = (0.0, 45.0, 90.0, 135.0)
SIGMAS = (1.0, 2.0, 4.0)  # pixels on 64×64
RRR_RANKS = (16, 32, 64, 128)
LAM = 1e2


def log(msg: str) -> None:
    line = f"[{time_mod.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G=2748):
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(L):
    Zi0 = row_zscore(L)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def _gabor_kernel(sigma: float, theta_deg: float, size: int = 21) -> np.ndarray:
    """Real even Gabor (cosine carrier); λ≈2σ matches scale."""
    theta = np.deg2rad(theta_deg)
    lam = max(2.0 * sigma, 2.0)
    half = size // 2
    y, x = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    x_t = x * np.cos(theta) + y * np.sin(theta)
    y_t = -x * np.sin(theta) + y * np.cos(theta)
    gauss = np.exp(-(x_t**2 + y_t**2) / (2.0 * sigma**2))
    wave = np.cos(2.0 * np.pi * x_t / lam)
    k = gauss * wave
    k -= k.mean()
    n = np.linalg.norm(k)
    return (k / n).astype(np.float32) if n > 0 else k.astype(np.float32)


def gabor_bank_features(img: np.ndarray) -> np.ndarray:
    """Multiscale oriented energy → pooled 8×8 maps per (σ,θ) → flat vector.

    Dim = 3 σ × 4 θ × 64 = 768 — OCF-aligned orientations.
    """
    x = img.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    parts = []
    for sig in SIGMAS:
        for th in THETAS:
            k = _gabor_kernel(sig, th)
            # even + odd approx via Hilbert-ish: use sobel of filtered as odd proxy
            resp = ndimage.convolve(x, k, mode="nearest")
            # energy + downsample 64→8
            e = np.abs(resp)
            e = e.reshape(8, 8, 8, 8).mean(axis=(1, 3))
            e = e / (e.max() + 1e-8)
            parts.append(e.ravel())
    return np.concatenate(parts, 0).astype(np.float32)


def ridge_fit(X, Y, lam=LAM):
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    D = X.shape[1]
    W = np.linalg.solve(X.T @ X + lam * np.eye(D), X.T @ Y)
    return W.astype(np.float32)


def rrr_fit(X, Y, rank: int, lam=LAM):
    """Reduced-rank regression via ridge then truncated SVD of W."""
    W = ridge_fit(X, Y, lam=lam).astype(np.float64)
    # SVD of W: keep top-r
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    r = min(rank, len(s))
    W_r = (U[:, :r] * s[:r]) @ Vt[:r, :]
    return W_r.astype(np.float32)


def build_pack(proto, mouse, targets, device):
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    Xrg, y, _ = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    Zw = embed_whitened(st, Xrg)
    model_rg, classes, p_rg = train_residual_adapter(
        Zw, y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
    )
    return dict(
        rg=rg, cz=cz, st=st, st_cz=st_cz, Zw=Zw, y=y,
        model_rg=model_rg, model_cz=model_cz, p_rg=p_rg, p_cz=p_cz, classes=classes,
    )


def eval_mouse(pack, items, bin_pics, Gbank_n, S, memo, device, *, W_dict):
    classes = pack["classes"]
    Xr = np.stack([pool(pack["rg"], it, huber=True) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=True) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    yt = np.array([int(it["target"]) for it in items], np.int64)

    L = blend(
        [
            adapter_logits(pack["model_rg"], Zq, pack["p_rg"], device),
            adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device),
            Zq @ pack["st"]["centroids_n"].T,
        ],
        W_3VIEW,
    )
    Zi = prepare_Zi(L)
    pred_b = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf_b = eval_ocf_closed_bank(pred_b, yt, bin_pics, memo, n_workers=4)
    m_b = float(ocf_b.mean())

    out = {"base": m_b}
    for name, W in W_dict.items():
        Yhat = (Zq @ W).astype(np.float32)
        Yn = Yhat / (np.linalg.norm(Yhat, axis=1, keepdims=True) + 1e-8)
        # open-set NN over 2748
        pred_nn = (Yn @ Gbank_n.T).argmax(1).astype(np.int64)
        ocf_nn = eval_ocf_closed_bank(pred_nn, yt, bin_pics, memo, n_workers=4)
        m_nn = float(ocf_nn.mean())
        # fuse with closed-set: cosine to train-class gabor prototypes
        L_g = Yn @ Gbank_n[classes].T
        Zi_f = 0.5 * row_zscore(Zi) + 0.5 * row_zscore(L_g)
        pred_f = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
        ocf_f = eval_ocf_closed_bank(pred_f, yt, bin_pics, memo, n_workers=4)
        m_f = float(ocf_f.mean())
        out[f"{name}_nn"] = m_nn
        out[f"{name}_fuse"] = m_f
        out[f"{name}_nn_d"] = m_nn - m_b
        out[f"{name}_fuse_d"] = m_f - m_b
    return out


def main():
    t0 = time_mod.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log(f"exp11 R1-B/D Gabor+RRR Fold-0 start device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    G = len(bin_pics)
    assert G == 2748

    # Cache Gabor bank (once)
    cache_p = OUT / "gabor_bank_2748.npz"
    if cache_p.exists():
        Gbank = np.load(cache_p)["G"].astype(np.float32)
        log(f"loaded Gabor bank {Gbank.shape}")
    else:
        log("building Gabor bank 2748×768…")
        Gbank = np.stack([gabor_bank_features(bin_pics[i]) for i in range(G)], 0)
        np.savez_compressed(cache_p, G=Gbank)
        log(f"saved {cache_p}")
    Gbank_n = Gbank / (np.linalg.norm(Gbank, axis=1, keepdims=True) + 1e-8)

    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0)

    per_mouse = {}
    for mouse in ("mice1", "mice2"):
        log(f"TRAIN {mouse}…")
        pack = build_pack(proto, mouse, targets, device)
        Ytr = Gbank[pack["y"].astype(np.int64)]
        W_dict = {"ridge": ridge_fit(pack["Zw"], Ytr, lam=LAM)}
        for r in RRR_RANKS:
            W_dict[f"rrr{r}"] = rrr_fit(pack["Zw"], Ytr, rank=r, lam=LAM)
            log(f"  fitted {mouse} rrr{r}")

        items = [it for it in proto["val_s1"] if it["mouse"] == mouse]
        assert len(items) == 340
        scores = eval_mouse(pack, items, bin_pics, Gbank_n, S, memo, device, W_dict=W_dict)
        per_mouse[mouse] = scores
        log(
            f"  {mouse} base={scores['base']:.3f} | "
            + " | ".join(
                f"{k}={scores[k]:.3f}(Δ{scores[k+'_d']:+.3f})"
                for k in sorted(scores)
                if k.endswith("_fuse") or k.endswith("_nn")
            )
        )
        memo.save()

    # Pick best arm by mean fuse Δ (prefer fuse; fallback nn)
    arms = [k for k in per_mouse["mice1"] if k.endswith("_fuse") or k.endswith("_nn")]
    def mean_d(a):
        key_d = a + "_d" if not a.endswith("_d") else a
        # arms are like rrr64_fuse → delta key rrr64_fuse_d
        dk = a + "_d"
        return float(np.mean([per_mouse[m][dk] for m in ("mice1", "mice2")]))

    best = max(arms, key=mean_d)
    best_d = mean_d(best)
    both_ge = all(per_mouse[m][best + "_d"] >= 0.50 for m in ("mice1", "mice2"))
    log(f"BEST arm={best} meanΔ={best_d:+.3f} both≥+0.50={both_ge}")

    summary = {
        "exp": "exp11_r1bd_gabor_rrr_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "champion": "exp10_mt_s2_sinkhorn",
        "per_mouse": per_mouse,
        "best_arm": best,
        "best_mean_delta": best_d,
        "gate_plus_0_50_both_mice": both_ge,
        "promote_fold1": bool(both_ge),
        "elapsed_s": time_mod.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print("\n=== exp11 R1-B/D Fold-0 Val-S1 ===")
    print(f"{'arm':16s} | mice1 Δ | mice2 Δ | mean Δ")
    for a in sorted(arms, key=mean_d, reverse=True):
        d1, d2 = per_mouse["mice1"][a + "_d"], per_mouse["mice2"][a + "_d"]
        print(f"{a:16s} | {d1:+7.3f} | {d2:+7.3f} | {0.5*(d1+d2):+.3f}")
    print(f"\nBEST={best} meanΔ={best_d:+.3f} promote_Fold1={both_ge}")
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
