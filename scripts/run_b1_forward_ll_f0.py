#!/usr/bin/env python3
"""B1 breakthrough feasibility: spatial forward p(z|g) via ridge glyph→rate (Fold-0 Val-S2).

Distinct from killed exp13 (diag-Gaussian in whitened Z): here we predict spike features
from glyph contour-PCA, score query likelihood under predicted μ_g, fuse with discriminative Zi.

INDUCTIVE. CPU. Full Val-S2 n=2408 both mice. No packaging. ALLOW_KAGGLE_SUBMIT=False.
Does not touch locked submissions.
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

OUT = ROOT / "runs" / "b1_forward_ll_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
ALPHA_GRID = (0.25, 0.5, 1.0, 2.0)
N_S2 = 2408
PCA_G = 128  # glyph contour PCA dim for forward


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


def ridge_W(X, Y, lam=1e2):
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    D = X.shape[1]
    return np.linalg.solve(X.T @ X + lam * np.eye(D), X.T @ Y).astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log("B1 forward LL Fold-0 Val-S2 device=cpu")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    # glyph features G (2748, PCA_G)
    Gfeat, _ = contour_pca_targets(bin_pics, d=PCA_G, device=device)
    if hasattr(Gfeat, "detach"):
        Gfeat = Gfeat.detach().cpu().numpy()
    Gfeat = np.asarray(Gfeat, dtype=np.float32)
    Gn = Gfeat / (np.linalg.norm(Gfeat, axis=1, keepdims=True) + 1e-8)
    targets_full, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0)

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"TRAIN {mouse}…")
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
        # Forward: glyph features → whitened spike mean (per training sample, then class mean)
        # W: (PCA_G, D) so μ_hat_g = Gn[g] @ W
        Wf = ridge_W(Gn[y], Zw, lam=1e2)
        mu_fwd = Gn @ Wf  # (2748, D) predicted embedding for every glyph
        # residual variance for LL
        pred_tr = Gn[y] @ Wf
        resid = Zw - pred_tr
        var = resid.var(0) + 1e-6
        inv_var = (1.0 / var).astype(np.float32)

        items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        assert len(items) == N_S2
        Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
        Xc = np.stack([pool(cz, it, huber=True) for it in items]).astype(np.float32)
        Zq = embed_whitened(st, Xr)
        Zqc = embed_whitened(st_cz, Xc)
        yt = np.array([int(it["target"]) for it in items], np.int64)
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
        log(f"  base={m_b:.3f}")

        # LL_ic = -0.5 sum_d inv_var_d (Zq_id - mu_fwd_cd)^2  for c in classes
        # Restrict to train classes columns
        Mu = mu_fwd[classes]  # (C,D)
        iv = inv_var.astype(np.float64)
        Z = Zq.astype(np.float64)
        M = Mu.astype(np.float64)
        z2 = (Z * Z) @ iv
        m2 = (M * M) @ iv
        cross = Z @ (M * iv[None, :]).T
        LL = (-0.5 * (z2[:, None] + m2[None, :] - 2.0 * cross)).astype(np.float32)

        pred_ll = soft_mbr(row_zscore(LL), classes, S, tau=TAU, top_m=TOP_M, K=64)
        m_ll = float(eval_ocf_closed_bank(pred_ll, yt, bin_pics, memo, n_workers=1).mean())
        best = {"arm": "ll_only", "ocf": m_ll, "delta": m_ll - m_b}
        log(f"  ll_only={m_ll:.3f} Δ={m_ll-m_b:+.3f}")
        for a in ALPHA_GRID:
            Zi_f = row_zscore(Zi) + float(a) * row_zscore(LL)
            pred = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
            m = float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())
            d = m - m_b
            log(f"  fuse_a{a}={m:.3f} Δ={d:+.3f}")
            if d > best["delta"]:
                best = {"arm": f"fuse_a{a}", "ocf": m, "delta": d}
        rows.append(
            {
                "mouse": mouse,
                "base": m_b,
                "ll_only": m_ll,
                "best_arm": best["arm"],
                "best_ocf": best["ocf"],
                "delta": best["delta"],
            }
        )
        memo.save()

    promote = bool(all(r["delta"] >= 0.30 for r in rows))
    summary = {
        "exp": "b1_forward_ll_f0",
        "fold": 0,
        "task": "S2",
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "rows": rows,
        "promote_fold1": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== B1 forward LL Fold-0 Val-S2 ===")
    for r in rows:
        print(
            f"{r['mouse']}: base={r['base']:.2f} ll={r['ll_only']:.2f} "
            f"{r['best_arm']}={r['best_ocf']:.2f} Δ={r['delta']:+.3f}"
        )
    print(f"promote_Fold1={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
