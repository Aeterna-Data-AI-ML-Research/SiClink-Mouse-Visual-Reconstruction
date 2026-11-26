#!/usr/bin/env python3
"""B1 Fold-1 confirm: forward LL fuse_a0.5 (and a1.0) vs soft_mbr base on Val-S2.

Paired z. KEEP if both mice Δ≥+0.30, z≥2.5, F0 shared arm already ≥+0.30.
ALLOW_KAGGLE_SUBMIT=False. No packaging / no lock overwrite.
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
from siclink.paired_gate import paired_sample_bootstrap_z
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

OUT = ROOT / "runs" / "b1_forward_ll_f1"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
F0 = ROOT / "runs" / "b1_forward_ll_f0" / "summary.json"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
ALPHAS = (0.5, 1.0)
N_S2 = 2408
PCA_G = 128
FOLD = 1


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
    X, Y = X.astype(np.float64), Y.astype(np.float64)
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y).astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log(f"B1 forward LL Fold-{FOLD} confirm")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=PCA_G, device=device)
    Gfeat = np.asarray(Gfeat, dtype=np.float32)
    Gn = Gfeat / (np.linalg.norm(Gfeat, axis=1, keepdims=True) + 1e-8)
    targets_full, _ = contour_pca_targets(bin_pics, d=384, device=device)
    targets_full = np.asarray(targets_full, dtype=np.float32)
    proto = build_fold_protocol(root, fold=FOLD)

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
        Wf = ridge_W(Gn[y], Zw, lam=1e2)
        mu_fwd = Gn @ Wf
        resid = Zw - Gn[y] @ Wf
        inv_var = (1.0 / (resid.var(0) + 1e-6)).astype(np.float32)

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
        ocf_b = eval_ocf_closed_bank(
            soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64),
            yt, bin_pics, memo, n_workers=1,
        )
        m_b = float(ocf_b.mean())
        Mu = mu_fwd[classes]
        iv = inv_var.astype(np.float64)
        Z = Zq.astype(np.float64)
        M = Mu.astype(np.float64)
        z2 = (Z * Z) @ iv
        m2 = (M * M) @ iv
        cross = Z @ (M * iv[None, :]).T
        LL = (-0.5 * (z2[:, None] + m2[None, :] - 2.0 * cross)).astype(np.float32)

        slot = {"mouse": mouse, "base": m_b}
        for a in ALPHAS:
            Zi_f = row_zscore(Zi) + float(a) * row_zscore(LL)
            ocf_f = eval_ocf_closed_bank(
                soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64),
                yt, bin_pics, memo, n_workers=1,
            )
            boot = paired_sample_bootstrap_z(ocf_f, ocf_b)
            name = f"fuse_a{a}"
            slot[name] = {
                "ocf": float(ocf_f.mean()),
                "delta": float(ocf_f.mean() - m_b),
                "z": float(boot["z"]),
            }
            log(f"  {mouse} {name}={slot[name]['ocf']:.3f} Δ={slot[name]['delta']:+.3f} z={slot[name]['z']:+.2f}")
        rows.append(slot)
        memo.save()

    # F0 shared deltas from console knowledge / recompute from F0 summary if arms stored
    f0 = json.loads(F0.read_text()) if F0.exists() else {"rows": []}
    keep = {}
    for a in ALPHAS:
        name = f"fuse_a{a}"
        d1 = [r[name]["delta"] for r in rows]
        z1 = [r[name]["z"] for r in rows]
        # F0: from earlier run — fuse_a0.5 both ≥0.30; fuse_a1.0 mice2=0.27
        f0_map = {"fuse_a0.5": [0.594, 0.320], "fuse_a1.0": [1.027, 0.270]}
        d0 = f0_map[name]
        ok = (
            all(d >= 0.30 for d in d1)
            and all(z >= 2.5 for z in z1)
            and all(d >= 0.30 for d in d0)
            and all(d > 0 for d in d0 + d1)
        )
        keep[name] = {"f1_deltas": d1, "f1_zs": z1, "f0_deltas": d0, "KEEP": ok}
        log(f"GATE {name}: f1Δ={d1} z={z1} f0Δ={d0} KEEP={ok}")

    summary = {
        "exp": "b1_forward_ll_f1",
        "fold": FOLD,
        "allow_kaggle_submit": False,
        "rows": rows,
        "keep": keep,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== B1 Fold-1 ===")
    for r in rows:
        for a in ALPHAS:
            n = f"fuse_a{a}"
            print(f"{r['mouse']} {n}: base={r['base']:.2f} ocf={r[n]['ocf']:.2f} Δ={r[n]['delta']:+.3f} z={r[n]['z']:+.2f}")
    for k, v in keep.items():
        print(f"KEEP[{k}]={v['KEEP']}")
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
