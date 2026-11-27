#!/usr/bin/env python3
"""Overnight Exp A: Forward encoding MAP with Ledoit-Wolf residual precision.

Materially different from killed B1 (diag-var LL + α-grid fuse on S2 only):
- PCA neural space (d=64) + Ledoit-Wolf Σ^{-1} Mahalanobis LL
- Pure MAP kept visible; ONE predeclared blend α=0.5 (not selected post-hoc)
- Val-S2 AND Val-S3, both mice, full fold sizes
- Report OCF + Recall@K + median GT rank (ranking diagnosis)

Per-mouse fits only (no cross-mouse unit identity). Train-only ridge.
ALLOW_KAGGLE_SUBMIT=False. No lock overwrite.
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
from sklearn.decomposition import PCA

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, pool, soft_mbr
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import load_pictures
from siclink.models.v1_forward import ledoit_wolf_precision, noise_precision_ll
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

OUT = ROOT / "runs" / "d4_encoding_map_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
PCA_G, PCA_Z, RIDGE_LAM = 128, 64, 1e2
BLEND_ALPHA = 0.5  # PREDECLARED — not tuned on confirmation results
EXPECTED = {"S2": 2408, "S3": 7224}
PROMOTE_DELTA = 0.50  # pure MAP or blend must clear both mice on a task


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


def ridge_W(X, Y, lam=RIDGE_LAM):
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    D = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(D), X.T @ Y).astype(np.float32)


def rank_stats(logits: np.ndarray, yt: np.ndarray, classes: np.ndarray) -> dict:
    """logits (N,C) over classes; return recall@k and median GT rank (1-based)."""
    c2i = {int(c): i for i, c in enumerate(classes)}
    ranks = []
    for i, t in enumerate(yt):
        ci = c2i.get(int(t))
        if ci is None:
            ranks.append(len(classes) + 1)
            continue
        order = np.argsort(-logits[i])
        r = int(np.where(order == ci)[0][0]) + 1
        ranks.append(r)
    ranks = np.asarray(ranks, np.int64)
    out = {"median_gt_rank": float(np.median(ranks)), "mean_gt_rank": float(np.mean(ranks))}
    for k in (5, 20, 100):
        out[f"recall_at_{k}"] = float(np.mean(ranks <= k))
    return out


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    # Freeze acceptance BEFORE results
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "hypothesis": "Mahalanobis encoding MAP ranks closed-set glyphs better than reverse decoding",
                "material_diff_vs_B1": "LW precision + PCA-Z + S2/S3 + recall metrics + single predeclared blend",
                "blend_alpha_predeclared": BLEND_ALPHA,
                "promote_delta": PROMOTE_DELTA,
                "promote_rule": "both mice Δ>=0.50 on S2 or S3 for pure_map OR blend_a0.5 vs soft_mbr base",
                "label": "LOCAL_CV_not_LB",
            },
            indent=2,
        )
    )
    device = torch.device("cpu")
    log("D4 encoding MAP Fold-0 device=cpu (LOCAL CV)")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=PCA_G, device=device)
    if hasattr(Gfeat, "detach"):
        Gfeat = Gfeat.detach().cpu().numpy()
    Gfeat = np.asarray(Gfeat, np.float32)
    Gn = Gfeat / (np.linalg.norm(Gfeat, axis=1, keepdims=True) + 1e-8)
    targets_full, _ = contour_pca_targets(bin_pics, d=384, device=device)
    if hasattr(targets_full, "detach"):
        targets_full = targets_full.detach().cpu().numpy()
    targets_full = np.asarray(targets_full, np.float32)
    proto = build_fold_protocol(root, fold=0)

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} ===")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        rg, cz = {}, {}
        for key, block in proto["blocks"].items():
            if not key.startswith(mouse + "/"):
                continue
            # distinct cache keys already used by load_raw
            raw = load_raw(key, block)
            rg[key] = rank_gauss_block(raw)
            mu, sd = raw.mean(0), raw.std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            cz[key] = soft_clip_np((raw - mu) / sd)

        Xrg, y, _ = explode(rg, fit)
        Xcz, _, _ = explode(cz, fit)
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)
        model_rg, classes, p_rg = train_residual_adapter(
            Zw, y, targets_full, device=device, epochs=EPOCHS, seed=SEED
        )
        model_cz, _, p_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, targets_full, device=device,
            epochs=max(6, EPOCHS // 2), seed=SEED,
        )

        # Neural PCA for LW
        pca = PCA(n_components=min(PCA_Z, Zw.shape[1], Zw.shape[0] - 1), random_state=SEED)
        Zp = pca.fit_transform(Zw).astype(np.float32)
        Wf = ridge_W(Gn[y], Zp, lam=RIDGE_LAM)
        mu_all = (Gn @ Wf).astype(np.float32)  # (2748, d)
        resid = Zp - Gn[y] @ Wf
        Prec = ledoit_wolf_precision(resid)
        log(f"  ridge+LW d_z={Zp.shape[1]} resid_n={len(resid)}")

        for tname, key, huber, n_exp in (
            ("S2", "val_s2", True, EXPECTED["S2"]),
            ("S3", "val_s3", False, EXPECTED["S3"]),
        ):
            items = [it for it in proto[key] if it["mouse"] == mouse]
            assert len(items) == n_exp, (mouse, tname, len(items))
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Xr = np.stack([pool(rg, it, huber=huber) for it in items]).astype(np.float32)
            Xc = np.stack([pool(cz, it, huber=huber) for it in items]).astype(np.float32)
            Zq = embed_whitened(st, Xr)
            Zqc = embed_whitened(st_cz, Xc)
            L = blend(
                [
                    adapter_logits(model_rg, Zq, p_rg, device),
                    adapter_logits(model_cz, Zqc, p_cz, device),
                    Zq @ st["centroids_n"].T,
                ],
                W_3VIEW,
            )
            Zi = prepare_Zi(L)
            pred_b = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
            m_b = float(eval_ocf_closed_bank(pred_b, yt, bin_pics, memo, n_workers=1).mean())
            rs_b = rank_stats(Zi, yt, classes)

            Zq_p = pca.transform(Zq).astype(np.float32)
            LL = noise_precision_ll(Zq_p, mu_all[classes], Prec)
            pred_map = soft_mbr(row_zscore(LL), classes, S, tau=TAU, top_m=TOP_M, K=64)
            m_map = float(eval_ocf_closed_bank(pred_map, yt, bin_pics, memo, n_workers=1).mean())
            rs_map = rank_stats(LL, yt, classes)

            Zi_f = row_zscore(Zi) + BLEND_ALPHA * row_zscore(LL)
            pred_bl = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
            m_bl = float(eval_ocf_closed_bank(pred_bl, yt, bin_pics, memo, n_workers=1).mean())
            rs_bl = rank_stats(Zi_f, yt, classes)

            row = {
                "slot": f"{tname}/{mouse}",
                "n": int(len(yt)),
                "base_ocf": m_b,
                "pure_map_ocf": m_map,
                "blend_a0.5_ocf": m_bl,
                "delta_pure": m_map - m_b,
                "delta_blend": m_bl - m_b,
                "rank_base": rs_b,
                "rank_pure_map": rs_map,
                "rank_blend": rs_bl,
            }
            rows.append(row)
            log(
                f"  {tname}/{mouse} base={m_b:.3f} map={m_map:.3f}(Δ{m_map-m_b:+.3f}) "
                f"blend={m_bl:.3f}(Δ{m_bl-m_b:+.3f}) "
                f"R@20 base={rs_b['recall_at_20']:.3f} map={rs_map['recall_at_20']:.3f} "
                f"medRank {rs_b['median_gt_rank']:.0f}→{rs_map['median_gt_rank']:.0f}"
            )
        memo.save()

    promote = {}
    for tname in ("S2", "S3"):
        ds_p = [r["delta_pure"] for r in rows if r["slot"].startswith(tname)]
        ds_b = [r["delta_blend"] for r in rows if r["slot"].startswith(tname)]
        promote[tname] = {
            "pure_map": bool(all(d >= PROMOTE_DELTA for d in ds_p)),
            "blend_a0.5": bool(all(d >= PROMOTE_DELTA for d in ds_b)),
        }
        log(f"TASK {tname} promote={promote[tname]} pure={ds_p} blend={ds_b}")

    summary = {
        "exp": "d4_encoding_map_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "label": "LOCAL_CV",
        "verified_lb_unchanged": 24.32489,
        "blend_alpha_predeclared": BLEND_ALPHA,
        "rows": rows,
        "promote": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== D4 encoding MAP Fold-0 (LOCAL CV ≠ LB) ===")
    for r in rows:
        print(
            f"{r['slot']:12s} base={r['base_ocf']:.2f} map={r['pure_map_ocf']:.2f} "
            f"blend={r['blend_a0.5_ocf']:.2f} Δp={r['delta_pure']:+.3f} Δb={r['delta_blend']:+.3f}"
        )
    print(f"promote={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
