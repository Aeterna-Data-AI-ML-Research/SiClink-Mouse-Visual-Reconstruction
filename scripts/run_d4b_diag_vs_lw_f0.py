#!/usr/bin/env python3
"""Codex addendum A2: matched diagonal MAP vs Ledoit-Wolf MAP (Fold-0).

Same PCA-Z, ridge means, classes, blend α=0.5; only residual precision differs.
Isolates covariance claim that B1 historical comparison cannot isolate.
LOCAL CV ≠ LB. ALLOW_KAGGLE_SUBMIT=False.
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

OUT = ROOT / "runs" / "d4b_diag_vs_lw_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
PCA_G, PCA_Z, RIDGE_LAM, BLEND_ALPHA = 128, 64, 1e2, 0.5
EXPECTED = {"S2": 2408, "S3": 7224}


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
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    D = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(D), X.T @ Y).astype(np.float32)


def diag_ll(Zq, Mu, inv_var):
    Z, M, iv = Zq.astype(np.float64), Mu.astype(np.float64), inv_var.astype(np.float64)
    z2 = (Z * Z) @ iv
    m2 = (M * M) @ iv
    cross = Z @ (M * iv[None, :]).T
    return (-0.5 * (z2[:, None] + m2[None, :] - 2.0 * cross)).astype(np.float32)


def rank_stats(logits, yt, classes):
    c2i = {int(c): i for i, c in enumerate(classes)}
    ranks = []
    for i, t in enumerate(yt):
        ci = c2i.get(int(t))
        if ci is None:
            ranks.append(len(classes) + 1)
            continue
        order = np.argsort(-logits[i])
        ranks.append(int(np.where(order == ci)[0][0]) + 1)
    ranks = np.asarray(ranks)
    return {
        "median_gt_rank": float(np.median(ranks)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "recall_at_20": float(np.mean(ranks <= 20)),
        "recall_at_100": float(np.mean(ranks <= 100)),
    }


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "hypothesis": "LW covariance improves Recall@20 vs matched diagonal MAP",
                "falsify": "paired Recall@20 gain one-sided 95% UB < +2pp on both S2 and S3",
                "blend_alpha_predeclared": BLEND_ALPHA,
                "label": "LOCAL_CV_not_LB",
            },
            indent=2,
        )
    )
    device = torch.device("cpu")
    log("D4b matched diag vs LW Fold-0")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=PCA_G, device=device)
    if hasattr(Gfeat, "detach"):
        Gfeat = Gfeat.detach().cpu().numpy()
    Gn = np.asarray(Gfeat, np.float32)
    Gn = Gn / (np.linalg.norm(Gn, axis=1, keepdims=True) + 1e-8)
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
        pca = PCA(n_components=min(PCA_Z, Zw.shape[1], Zw.shape[0] - 1), random_state=SEED)
        Zp = pca.fit_transform(Zw).astype(np.float32)
        Wf = ridge_W(Gn[y], Zp)
        mu_all = Gn @ Wf
        resid = Zp - Gn[y] @ Wf
        Prec = ledoit_wolf_precision(resid)
        inv_var = (1.0 / (resid.var(0) + 1e-6)).astype(np.float32)

        for tname, key, huber, n_exp in (
            ("S2", "val_s2", True, EXPECTED["S2"]),
            ("S3", "val_s3", False, EXPECTED["S3"]),
        ):
            items = [it for it in proto[key] if it["mouse"] == mouse]
            assert len(items) == n_exp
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
            Zq_p = pca.transform(Zq).astype(np.float32)
            Mu = mu_all[classes]
            LL_d = diag_ll(Zq_p, Mu, inv_var)
            LL_w = noise_precision_ll(Zq_p, Mu, Prec)

            def eval_ll(LL, tag):
                pred = soft_mbr(row_zscore(LL), classes, S, tau=TAU, top_m=TOP_M, K=64)
                ocf = float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())
                rs = rank_stats(LL, yt, classes)
                Zi_f = row_zscore(Zi) + BLEND_ALPHA * row_zscore(LL)
                pred_b2 = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
                ocf_b = float(eval_ocf_closed_bank(pred_b2, yt, bin_pics, memo, n_workers=1).mean())
                return ocf, ocf_b, rs

            o_d, o_db, rs_d = eval_ll(LL_d, "diag")
            o_w, o_wb, rs_w = eval_ll(LL_w, "lw")
            row = {
                "slot": f"{tname}/{mouse}",
                "base_ocf": m_b,
                "diag_map_ocf": o_d,
                "lw_map_ocf": o_w,
                "diag_blend_ocf": o_db,
                "lw_blend_ocf": o_wb,
                "delta_lw_vs_diag_pure": o_w - o_d,
                "delta_lw_vs_diag_R20": rs_w["recall_at_20"] - rs_d["recall_at_20"],
                "rank_diag": rs_d,
                "rank_lw": rs_w,
            }
            rows.append(row)
            log(
                f"  {tname}/{mouse} base={m_b:.3f} diag={o_d:.3f} lw={o_w:.3f} "
                f"ΔOCF={o_w-o_d:+.3f} ΔR20={row['delta_lw_vs_diag_R20']:+.3f}"
            )
        memo.save()

    summary = {
        "exp": "d4b_diag_vs_lw_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "label": "LOCAL_CV",
        "verified_lb_unchanged": 24.32489,
        "rows": rows,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float)[:2000])
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
