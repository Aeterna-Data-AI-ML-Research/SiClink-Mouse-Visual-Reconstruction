#!/usr/bin/env python3
"""exp18 / R8: NMF stroke dictionary decode for Val-S1 Fold-0 (open-set).

Train-only NMF atoms on SEEN glyphs; ridge Zw→coeffs; retrieve over full 2748 bank.
Arms: coeff-NN, recon→contour-NN, fuse with closed-set soft_mbr (seen classes).
Gate: Δ≥+0.50 both mice vs base (R1-style) then Fold-1.
ALLOW_KAGGLE_SUBMIT=False. CPU. No packaging. No external OCR.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy import ndimage
from sklearn.decomposition import NMF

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

OUT = ROOT / "runs" / "exp18_stroke_dict_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
N_ATOMS = 64
RIDGE_LAM = 1e2
FUSE_W = (0.5, 0.5)  # closed Zi vs stroke coeff logits over seen


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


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
    x = img.astype(np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    e = np.hypot(ndimage.sobel(x, axis=1), ndimage.sobel(x, axis=0))
    e = e.reshape(16, 4, 16, 4).mean(axis=(1, 3))
    e = e / (e.max() + 1e-8)
    return e.astype(np.float32).ravel()


def ridge_fit(X, Y, lam=RIDGE_LAM):
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    D = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(D), X.T @ Y).astype(np.float32)


def nnls_coeffs(W: np.ndarray, V: np.ndarray, n_iter: int = 40) -> np.ndarray:
    """Approximate H for V≈W@H with multiplicative updates (N,K). W is (D,K)."""
    # V (N,D), W (D,K) → H (N,K)
    eps = 1e-8
    N = V.shape[0]
    K = W.shape[1]
    H = np.full((N, K), 1.0 / K, np.float64)
    Wt = W.T
    WtV = V @ W  # (N,K) if V is (N,D) and W (D,K) → V@W
    WtW = Wt @ W  # (K,K)
    for _ in range(n_iter):
        H *= (V @ W) / (H @ WtW + eps)
    return H.astype(np.float32)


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
    log(f"exp18 stroke dict Fold-0 device={device} atoms={N_ATOMS}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    pics = load_pictures(root)
    bin_pics = binarize_glyphs(pics)
    G = len(bin_pics)
    assert G == 2748
    V_all = (bin_pics.astype(np.float32) / 255.0).reshape(G, -1)
    Cbank = np.stack([contour_map_16(bin_pics[i]) for i in range(G)], 0).astype(np.float32)
    Cn = Cbank / (np.linalg.norm(Cbank, axis=1, keepdims=True) + 1e-8)

    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0)
    from siclink.validation import make_fold_splits

    split = make_fold_splits(bin_pics)[0]
    seen = split.seen_targets
    unseen = split.unseen_targets
    log(f"seen={len(seen)} unseen={len(unseen)}")

    # NMF on unique seen glyph images (train-only atoms)
    V_seen = V_all[seen]
    log("fit NMF…")
    nmf = NMF(
        n_components=N_ATOMS,
        init="nndsvda",
        max_iter=400,
        random_state=SEED,
        l1_ratio=0.0,
    )
    nmf.fit(V_seen)
    W_sk = nmf.components_.astype(np.float64)  # (K, D); V ≈ H @ W_sk
    # encode full bank via multiplicative NNLS
    log("encode bank coeffs…")
    H_bank = nnls_coeffs(W_sk.T, V_all.astype(np.float64), n_iter=50)  # W=(D,K)
    Hn = H_bank / (np.linalg.norm(H_bank, axis=1, keepdims=True) + 1e-8)

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"TRAIN {mouse}…")
        pack = build_pack(proto, mouse, targets, device)
        classes = pack["classes"]
        # ridge Zw → NMF coeffs of train sample glyphs
        Ytr = H_bank[pack["y"].astype(np.int64)]
        Wr = ridge_fit(pack["Zw"], Ytr)

        items = [it for it in proto["val_s1"] if it["mouse"] == mouse]
        assert len(items) == 340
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
        m_b = float(eval_ocf_closed_bank(pred_b, yt, bin_pics, memo, n_workers=1).mean())

        Hhat = (Zq @ Wr).astype(np.float32)
        Hhat = np.maximum(Hhat, 0.0)
        Hhatn = Hhat / (np.linalg.norm(Hhat, axis=1, keepdims=True) + 1e-8)
        pred_h = (Hhatn @ Hn.T).argmax(1).astype(np.int64)
        m_h = float(eval_ocf_closed_bank(pred_h, yt, bin_pics, memo, n_workers=1).mean())

        # reconstruct → contour NN  (Hhat @ W_sk → (N,D))
        recon = (Hhat.astype(np.float64) @ W_sk).reshape(-1, 64, 64)
        Chat = np.stack(
            [contour_map_16((np.clip(recon[i], 0, 1) * 255).astype(np.uint8)) for i in range(len(recon))],
            0,
        )
        Chatn = Chat / (np.linalg.norm(Chat, axis=1, keepdims=True) + 1e-8)
        pred_c = (Chatn @ Cn.T).argmax(1).astype(np.int64)
        m_c = float(eval_ocf_closed_bank(pred_c, yt, bin_pics, memo, n_workers=1).mean())

        # fuse closed Zi with stroke coeff sim to seen classes
        L_s = Hhatn @ Hn[classes].T
        Zi_f = FUSE_W[0] * row_zscore(Zi) + FUSE_W[1] * row_zscore(L_s)
        pred_f = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
        m_f = float(eval_ocf_closed_bank(pred_f, yt, bin_pics, memo, n_workers=1).mean())

        row = dict(
            mouse=mouse,
            base=m_b,
            coeff_nn=m_h,
            recon_contour_nn=m_c,
            fuse=m_f,
            delta_coeff=m_h - m_b,
            delta_recon=m_c - m_b,
            delta_fuse=m_f - m_b,
        )
        rows.append(row)
        log(
            f"  {mouse} base={m_b:.3f} coeffNN={m_h:.3f} (Δ={m_h-m_b:+.3f}) "
            f"reconC={m_c:.3f} (Δ={m_c-m_b:+.3f}) fuse={m_f:.3f} (Δ={m_f-m_b:+.3f})"
        )
        memo.save()

    promote = {
        "coeff": bool(all(r["delta_coeff"] >= 0.50 for r in rows)),
        "recon": bool(all(r["delta_recon"] >= 0.50 for r in rows)),
        "fuse": bool(all(r["delta_fuse"] >= 0.50 for r in rows)),
    }
    summary = dict(
        exp="exp18_stroke_dict_f0",
        fold=0,
        n_atoms=N_ATOMS,
        allow_kaggle_submit=False,
        champion="exp10_mt_s2_sinkhorn",
        rows=rows,
        promote=promote,
        elapsed_s=time.perf_counter() - t0,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    # save atoms for inspection
    np.savez_compressed(OUT / "nmf_atoms.npz", W_sk=W_sk.astype(np.float32), H_bank=H_bank)
    print("\n=== exp18 R8 Fold-0 Val-S1 ===")
    for r in rows:
        print(
            f"{r['mouse']}: base={r['base']:.2f} coeffNN={r['coeff_nn']:.2f} "
            f"reconC={r['recon_contour_nn']:.2f} fuse={r['fuse']:.2f}"
        )
    print(f"promote={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
