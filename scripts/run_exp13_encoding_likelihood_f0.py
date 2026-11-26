#!/usr/bin/env python3
"""exp13 / R3: Shrinkage Gaussian encoding likelihood rerank (Fold-0 full Val-S2/S3).

Train per-glyph mean μ_g in whitened space; score log p(z|g) with shared diag cov
(shrinkage λ toward identity). Fuse with discriminative Zi: Zi' = Zi + β loglik.

INDUCTIVE. Gate: Δ≥+0.30 both mice on a task → Fold-1 later.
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

OUT = ROOT / "runs" / "exp13_encoding_likelihood_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
SHRINK = 0.1
BETA_LL_GRID = (0.25, 0.50, 1.00, 2.00)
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


def fit_encoding(Zw: np.ndarray, y: np.ndarray, classes: np.ndarray, shrink=SHRINK):
    """Per-class mean + shared diag variance (shrinkage to mean variance)."""
    C, D = len(classes), Zw.shape[1]
    c2i = {int(c): i for i, c in enumerate(classes)}
    mu = np.zeros((C, D), np.float64)
    counts = np.zeros(C, np.int64)
    for i, yi in enumerate(y):
        j = c2i[int(yi)]
        mu[j] += Zw[i]
        counts[j] += 1
    mu /= np.maximum(counts[:, None], 1)
    # residuals
    resid = np.empty_like(Zw, dtype=np.float64)
    for i, yi in enumerate(y):
        resid[i] = Zw[i] - mu[c2i[int(yi)]]
    var = resid.var(axis=0) + 1e-6
    var = (1.0 - shrink) * var + shrink * float(var.mean())
    inv_var = 1.0 / var
    return mu.astype(np.float32), inv_var.astype(np.float32)


def loglik_matrix(Zq: np.ndarray, mu: np.ndarray, inv_var: np.ndarray) -> np.ndarray:
    """(N,C) Gaussian log-density up to const: -0.5 Σ (z-μ)^2 / σ^2."""
    # ||z||^2 term shared across classes for ranking if inv_var fixed — keep full
    # LL_ic = -0.5 * sum_d inv_var_d * (Z_id - mu_cd)^2
    # expand: -0.5 * (Z^2·iv + mu^2·iv - 2 Z·(mu*iv))
    iv = inv_var.astype(np.float64)
    Z = Zq.astype(np.float64)
    M = mu.astype(np.float64)
    z2 = (Z * Z) @ iv  # (N,)
    m2 = (M * M) @ iv  # (C,)
    cross = Z @ (M * iv[None, :]).T  # (N,C)
    LL = -0.5 * (z2[:, None] + m2[None, :] - 2.0 * cross)
    return LL.astype(np.float32)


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
    mu, inv_var = fit_encoding(Zw, y, classes)
    return dict(
        rg=rg, cz=cz, st=st, st_cz=st_cz, Zw=Zw, y=y, mu=mu, inv_var=inv_var,
        model_rg=model_rg, model_cz=model_cz, p_rg=p_rg, p_cz=p_cz, classes=classes,
    )


def eval_slot(pack, items, device, S, bin_pics, memo, *, huber: bool):
    classes = pack["classes"]
    Xr = np.stack([pool(pack["rg"], it, huber=huber) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=huber) for it in items]).astype(np.float32)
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
    ocf_b = eval_ocf_closed_bank(pred_b, yt, bin_pics, memo, n_workers=1)
    m_b = float(ocf_b.mean())
    LL = loglik_matrix(Zq, pack["mu"], pack["inv_var"])
    # likelihood-only
    pred_ll = soft_mbr(row_zscore(LL), classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf_ll = eval_ocf_closed_bank(pred_ll, yt, bin_pics, memo, n_workers=1)
    m_ll = float(ocf_ll.mean())
    best = {"arm": "ll_only", "ocf": m_ll, "delta": m_ll - m_b}
    for b in BETA_LL_GRID:
        Zi_f = row_zscore(Zi) + float(b) * row_zscore(LL)
        pred = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
        ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1)
        m = float(ocf.mean())
        d = m - m_b
        if d > best["delta"]:
            best = {"arm": f"fuse_b{b}", "ocf": m, "delta": d}
    return {"base": m_b, "ll_only": m_ll, "best": best}


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log(f"exp13 encoding likelihood Fold-0 device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0)

    results = {}
    for mouse in ("mice1", "mice2"):
        log(f"TRAIN {mouse}…")
        pack = build_pack(proto, mouse, targets, device)
        results[mouse] = {}
        for tname, key, huber in (("S2", "val_s2", True), ("S3", "val_s3", False)):
            items = [it for it in proto[key] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[tname]
            log(f"  eval {tname} n={len(items)}…")
            sc = eval_slot(pack, items, device, S, bin_pics, memo, huber=huber)
            results[mouse][tname] = sc
            log(
                f"  {mouse}/{tname} base={sc['base']:.3f} ll={sc['ll_only']:.3f} "
                f"best={sc['best']['arm']} OCF={sc['best']['ocf']:.3f} Δ={sc['best']['delta']:+.3f}"
            )
        memo.save()

    # pick best arm name per task by mean Δ
    summary_rows = []
    promote = {}
    for tname in ("S2", "S3"):
        # use each mouse's own best arm — report both; also common arm fuse_b*
        deltas = []
        for mouse in ("mice1", "mice2"):
            sc = results[mouse][tname]
            deltas.append(sc["best"]["delta"])
            summary_rows.append(
                {
                    "slot": f"{tname}/{mouse}",
                    "base": sc["base"],
                    "ll_only": sc["ll_only"],
                    "best_arm": sc["best"]["arm"],
                    "best_ocf": sc["best"]["ocf"],
                    "delta": sc["best"]["delta"],
                }
            )
        promote[tname] = bool(all(d >= 0.30 for d in deltas))
        log(f"TASK {tname} promote_Fold1={promote[tname]} meanΔ={float(np.mean(deltas)):+.3f}")

    summary = {
        "exp": "exp13_encoding_likelihood_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "champion": "exp10_mt_s2_sinkhorn",
        "rows": summary_rows,
        "promote": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== exp13 R3 Fold-0 ===")
    for r in summary_rows:
        print(
            f"{r['slot']:12s} base={r['base']:.2f} ll={r['ll_only']:.2f} "
            f"{r['best_arm']}={r['best_ocf']:.2f} Δ={r['delta']:+.3f}"
        )
    print(f"promote={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
