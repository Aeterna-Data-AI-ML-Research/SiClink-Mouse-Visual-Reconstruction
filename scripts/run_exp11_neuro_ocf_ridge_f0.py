#!/usr/bin/env python3
"""exp11 / R1-A: Ridge → 16×16 contour maps + glyph retrieval (Fold-0 full Val-S1).

Inductive. Compare vs prepare_Zi soft_mbr closed-set base on Val-S1 (n=340/mouse).
Also report open-set retrieval over full 2748 glyph bank (contour NN).
ALLOW_KAGGLE_SUBMIT=False. CPU. No packaging.
"""
from __future__ import annotations

import json
import os
import sys
import time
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

OUT = ROOT / "runs" / "exp11_neuro_ocf_ridge_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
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


def contour_map_16(img: np.ndarray) -> np.ndarray:
    """Sobel energy → 16×16 (metric-aligned cheap proxy)."""
    x = img.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    gx = ndimage.sobel(x, axis=1)
    gy = ndimage.sobel(x, axis=0)
    e = np.hypot(gx, gy)
    # block mean 64→16
    e = e.reshape(16, 4, 16, 4).mean(axis=(1, 3))
    e = e / (e.max() + 1e-8)
    return e.astype(np.float32).ravel()  # 256


def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float = 1e2) -> np.ndarray:
    """Y ≈ X @ W; W = (X'X + λI)^{-1} X'Y."""
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    D = X.shape[1]
    A = X.T @ X + lam * np.eye(D)
    W = np.linalg.solve(A, X.T @ Y)
    return W.astype(np.float32)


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


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log(f"exp11 R1-A ridge contour Fold-0 start device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    pics = load_pictures(root)
    bin_pics = binarize_glyphs(pics)
    G = len(bin_pics)
    assert G == 2748
    # contour bank for all glyphs
    Cbank = np.stack([contour_map_16(bin_pics[i]) for i in range(G)], 0).astype(np.float32)
    Cn = Cbank / (np.linalg.norm(Cbank, axis=1, keepdims=True) + 1e-8)

    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0)

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"TRAIN {mouse}…")
        pack = build_pack(proto, mouse, targets, device)
        classes = pack["classes"]
        # ridge: Zw → contour of train glyph
        Ytr = Cbank[pack["y"].astype(np.int64)]
        W = ridge_fit(pack["Zw"], Ytr, lam=1e2)

        items = [it for it in proto["val_s1"] if it["mouse"] == mouse]
        assert len(items) == 340
        Xr = np.stack([pool(pack["rg"], it, huber=True) for it in items]).astype(np.float32)
        Xc = np.stack([pool(pack["cz"], it, huber=True) for it in items]).astype(np.float32)
        Zq = embed_whitened(pack["st"], Xr)
        Zqc = embed_whitened(pack["st_cz"], Xc)
        yt = np.array([int(it["target"]) for it in items], np.int64)

        # Base closed-set soft_mbr
        L = blend(
            [
                adapter_logits(pack["model_rg"], Zq, pack["p_rg"], device),
                adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device),
                Zq @ pack["st"]["centroids_n"].T,
            ],
            W_3VIEW,
        )
        Zi = prepare_Zi(L)
        pred_base = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
        ocf_base = eval_ocf_closed_bank(pred_base, yt, bin_pics, memo, n_workers=4)
        m_base = float(ocf_base.mean())

        # Contour NN over full 2748 (open-set capable)
        Chat = (Zq @ W).astype(np.float32)
        Chatn = Chat / (np.linalg.norm(Chat, axis=1, keepdims=True) + 1e-8)
        pred_c = (Chatn @ Cn.T).argmax(axis=1).astype(np.int64)
        ocf_c = eval_ocf_closed_bank(pred_c, yt, bin_pics, memo, n_workers=4)
        m_c = float(ocf_c.mean())

        # Fuse: average z-scored closed-set Zi with contour cosine to train classes only
        c2i = {int(c): i for i, c in enumerate(classes)}
        L_c = Chatn @ Cn[classes].T  # (N, 2408)
        Zi_f = 0.5 * row_zscore(Zi) + 0.5 * row_zscore(L_c)
        pred_f = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
        ocf_f = eval_ocf_closed_bank(pred_f, yt, bin_pics, memo, n_workers=4)
        m_f = float(ocf_f.mean())

        # Open-set oracle among 2748 via contour (diagnostic)
        # already pred_c
        row = dict(
            mouse=mouse,
            n=340,
            base_closed_mbr=m_base,
            contour_nn_2748=m_c,
            fuse_closed_mbr=m_f,
            delta_contour_vs_base=m_c - m_base,
            delta_fuse_vs_base=m_f - m_base,
            gate_plus_0_50_contour=bool(m_c - m_base >= 0.50),
            gate_plus_0_50_fuse=bool(m_f - m_base >= 0.50),
        )
        rows.append(row)
        log(
            f"  {mouse} base={m_base:.3f} contourNN={m_c:.3f} (Δ={m_c-m_base:+.3f}) "
            f"fuse={m_f:.3f} (Δ={m_f-m_base:+.3f})"
        )
        memo.save()

    summary = dict(
        exp="exp11_neuro_ocf_ridge_f0",
        fold=0,
        allow_kaggle_submit=False,
        champion="exp10_mt_s2_sinkhorn",
        rows=rows,
        mean_delta_contour=float(np.mean([r["delta_contour_vs_base"] for r in rows])),
        mean_delta_fuse=float(np.mean([r["delta_fuse_vs_base"] for r in rows])),
        elapsed_s=time.perf_counter() - t0,
        next="If Δ≥+0.50 on both mice → Fold-1 confirm; else try RRR / Gabor banks (R1-B/D)",
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== exp11 R1-A Fold-0 Val-S1 ===")
    for r in rows:
        print(
            f"{r['mouse']}: base={r['base_closed_mbr']:.2f} contourNN={r['contour_nn_2748']:.2f} "
            f"fuse={r['fuse_closed_mbr']:.2f} | gate_contour={r['gate_plus_0_50_contour']} "
            f"gate_fuse={r['gate_plus_0_50_fuse']}"
        )
    print(f"mean Δ contour={summary['mean_delta_contour']:+.3f} fuse={summary['mean_delta_fuse']:+.3f}")
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
