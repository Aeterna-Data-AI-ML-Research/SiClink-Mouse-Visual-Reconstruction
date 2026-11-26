#!/usr/bin/env python3
"""exp16 diagnostic: fuse_rc5 vs sinkhorn_only on Val-S2 Fold-0 (both mice).

TRANSDUCTIVE Sinkhorn τ=0.5 on base logits vs inductive fuse_rc5_a0.5 soft_mbr
vs Sinkhorn on rc5-fused logits. Comparator mandatory before replacing champion T2.
ALLOW_KAGGLE_SUBMIT=False. CPU. No packaging.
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

from siclink.autoresearch.closed_set_cv import (
    CACHE,
    blend,
    explode,
    load_raw,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import apply_vst, count_matrix, load_pictures, raised_cosine_basis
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

OUT = ROOT / "runs" / "exp16_rc5_vs_sinkhorn_f0"
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
TAU_SK, N_SK, ALPHA = 0.5, 20, 0.5
N_S2 = 2408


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


def sinkhorn_knopp(L: np.ndarray, tau: float = TAU_SK, n_iters: int = N_SK) -> np.ndarray:
    """Balanced Sinkhorn on softmax logits → doubly-stochastic (N,C)."""
    log_p = L / max(tau, 1e-6)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    P = np.exp(log_p)
    P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    for _ in range(n_iters):
        P = P / P.sum(axis=0, keepdims=True).clip(1e-12)
        P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def sinkhorn_mbr(Zi, classes, S, tau_sk=TAU_SK):
    """Use Sinkhorn posterior as soft weights; MBR over top candidates from Zi."""
    P = sinkhorn_knopp(Zi, tau=tau_sk)
    classes = np.asarray(classes, np.int64)
    N = len(Zi)
    top_m, K = TOP_M, 64
    top = np.argpartition(-Zi, min(top_m, Zi.shape[1] - 1), axis=1)[:, :top_m]
    cand = np.argpartition(-Zi, min(K, Zi.shape[1] - 1), axis=1)[:, :K]
    pred = np.empty(N, np.int64)
    rows = np.arange(N)[:, None]
    post = P[rows, top]
    post = post / post.sum(1, keepdims=True).clip(1e-8)
    for i in range(N):
        t_ids, c_ids = classes[top[i]], classes[cand[i]]
        exp_s = S[np.ix_(c_ids, t_ids)] @ post[i]
        pred[i] = int(c_ids[int(np.argmax(exp_s))])
    return pred


def _cube(block, bin_ms):
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    T = flat.shape[1] // block.n_units
    return flat.reshape(len(block), block.n_units, T)


def feat_rc5(block):
    cube = _cube(block, 5)
    win = cube[:, :, 4:44]
    B = raised_cosine_basis(win.shape[2], n_basis=8)
    proj = apply_vst(np.einsum("nut,tb->nub", win, B).reshape(len(block), -1), "anscombe")
    coarse = apply_vst(_cube(block, 40)[:, :, :6].reshape(len(block), -1), "anscombe")
    rate = win.mean(axis=(1, 2)).reshape(-1, 1)
    burst = win.max(axis=2).mean(axis=1).reshape(-1, 1)
    return np.concatenate([proj, coarse, rate, burst], 1).astype(np.float32)


def load_rc5(key, block):
    FEAT.mkdir(parents=True, exist_ok=True)
    p = FEAT / f"rc5__{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    X = feat_rc5(block)
    np.savez_compressed(p, X=X)
    return X.astype(np.float32)


def build_view_pack(feat_cache, fit_items, targets, device):
    rg, cz = {}, {}
    for key, raw in feat_cache.items():
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
    Xrg, y, _ = explode(rg, fit_items)
    Xcz, _, _ = explode(cz, fit_items)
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
        rg=rg, cz=cz, st=st, st_cz=st_cz,
        model_rg=model_rg, model_cz=model_cz, p_rg=p_rg, p_cz=p_cz, classes=classes,
    )


def logits_for(pack, items, device):
    Xr = np.stack([pool(pack["rg"], it, huber=True) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=True) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    return blend(
        [
            adapter_logits(pack["model_rg"], Zq, pack["p_rg"], device),
            adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device),
            Zq @ pack["st"]["centroids_n"].T,
        ],
        W_3VIEW,
    )


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log("exp16 rc5 vs sinkhorn Val-S2 F0")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0)

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"TRAIN {mouse}…")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        base_raw = {
            key: load_raw(key, block)
            for key, block in proto["blocks"].items()
            if key.startswith(mouse + "/")
        }
        rc5_raw = {
            key: load_rc5(key, block)
            for key, block in proto["blocks"].items()
            if key.startswith(mouse + "/")
        }
        pb = build_view_pack(base_raw, fit, targets, device)
        pr = build_view_pack(rc5_raw, fit, targets, device)
        classes = pb["classes"]
        items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        assert len(items) == N_S2
        yt = np.array([int(it["target"]) for it in items], np.int64)

        Zi_b = prepare_Zi(logits_for(pb, items, device))
        Zi_r = prepare_Zi(logits_for(pr, items, device))
        Zi_f = (1.0 - ALPHA) * Zi_b + ALPHA * Zi_r

        arms = {
            "soft_mbr_base": soft_mbr(Zi_b, classes, S, tau=TAU, top_m=TOP_M, K=64),
            "sinkhorn_only": sinkhorn_mbr(Zi_b, classes, S),
            "fuse_rc5_soft": soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64),
            "fuse_rc5_sinkhorn": sinkhorn_mbr(Zi_f, classes, S),
        }
        slot = {"mouse": mouse}
        for name, pred in arms.items():
            m = float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())
            slot[name] = m
            log(f"  {mouse}/{name}={m:.3f}")
        slot["delta_rc5_vs_sk"] = slot["fuse_rc5_soft"] - slot["sinkhorn_only"]
        slot["delta_rc5sk_vs_sk"] = slot["fuse_rc5_sinkhorn"] - slot["sinkhorn_only"]
        rows.append(slot)
        memo.save()

    promote_vs_sk = {
        "fuse_rc5_soft": bool(all(r["delta_rc5_vs_sk"] >= 0.30 for r in rows)),
        "fuse_rc5_sinkhorn": bool(all(r["delta_rc5sk_vs_sk"] >= 0.30 for r in rows)),
    }
    summary = {
        "exp": "exp16_rc5_vs_sinkhorn_f0",
        "fold": 0,
        "tag": "TRANSDUCTIVE_comparator",
        "allow_kaggle_submit": False,
        "rows": rows,
        "promote_vs_sinkhorn_only": promote_vs_sk,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== rc5 vs sinkhorn_only S2 F0 ===")
    for r in rows:
        print(
            f"{r['mouse']}: base={r['soft_mbr_base']:.2f} sk={r['sinkhorn_only']:.2f} "
            f"rc5={r['fuse_rc5_soft']:.2f} rc5∘sk={r['fuse_rc5_sinkhorn']:.2f} "
            f"Δrc5-sk={r['delta_rc5_vs_sk']:+.3f} Δrc5sk-sk={r['delta_rc5sk_vs_sk']:+.3f}"
        )
    print(f"promote_vs_sk={promote_vs_sk} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
