#!/usr/bin/env python3
"""B3 Fold-1: S2 fuse_a1.0 vs base + S1 open-set contour NN (full 2748).

F0: S2 fuse_a1.0 Δ=+3.23/+0.45; S1 osNN≈32/26 vs closed base≈21/20.
KEEP S2: Δ≥0.30 z≥2.5 both mice + F0. S1 osNN: Δ≥0.50 both mice.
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
import torch.nn as nn
import torch.nn.functional as F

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

OUT = ROOT / "runs" / "b3_contrastive_f1"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
CONTRAST_EP, BS, LR, TEMP, ALPHA = 12, 512, 1e-3, 0.07, 1.0
D_PROJ = 256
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


class Proj(nn.Module):
    def __init__(self, din, dout=D_PROJ):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, dout), nn.GELU(), nn.Linear(dout, dout))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def train_contrastive(Zw, y, G_all, device):
    torch.manual_seed(SEED)
    sp, gp = Proj(Zw.shape[1]).to(device), Proj(G_all.shape[1]).to(device)
    opt = torch.optim.AdamW(list(sp.parameters()) + list(gp.parameters()), lr=LR, weight_decay=1e-2)
    X = torch.from_numpy(Zw.astype(np.float32))
    yg = torch.from_numpy(y.astype(np.int64))
    G = torch.from_numpy(G_all.astype(np.float32)).to(device)
    n = len(X)
    for ep in range(CONTRAST_EP):
        perm = torch.randperm(n)
        for i in range(0, n, BS):
            idx = perm[i : i + BS]
            if len(idx) < 8:
                continue
            zs = sp(X[idx].to(device))
            gg = gp(G[yg[idx]])
            loss = F.cross_entropy(zs @ gg.T / TEMP, torch.arange(len(idx), device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        Gemb = gp(G).cpu().numpy().astype(np.float32)
    return sp, Gemb


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log(f"B3 Fold-{FOLD} S2 fuse + S1 open-set NN")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=device)
    Gfeat = np.asarray(Gfeat, dtype=np.float32)
    proto = build_fold_protocol(root, fold=FOLD)

    s2_rows, s1_rows = [], []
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
            Zw, y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        model_cz, _, p_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, Gfeat, device=device,
            epochs=max(6, EPOCHS // 2), seed=SEED,
        )
        sp, Gemb = train_contrastive(Zw, y, Gfeat, device)
        Gn_cls = Gemb[classes]
        Gn_cls = Gn_cls / (np.linalg.norm(Gn_cls, axis=1, keepdims=True) + 1e-8)
        G_all = Gemb / (np.linalg.norm(Gemb, axis=1, keepdims=True) + 1e-8)

        # S2
        items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        assert len(items) == 2408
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
            soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64), yt, bin_pics, memo, n_workers=1
        )
        with torch.no_grad():
            Zp = sp(torch.from_numpy(Zq).to(device)).cpu().numpy()
        L_c = Zp @ Gn_cls.T
        Zi_f = row_zscore(Zi) + ALPHA * row_zscore(L_c)
        ocf_f = eval_ocf_closed_bank(
            soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64), yt, bin_pics, memo, n_workers=1
        )
        boot = paired_sample_bootstrap_z(ocf_f, ocf_b)
        s2_rows.append(
            {
                "mouse": mouse,
                "base": float(ocf_b.mean()),
                "fuse": float(ocf_f.mean()),
                "delta": float(ocf_f.mean() - ocf_b.mean()),
                "z": float(boot["z"]),
            }
        )
        log(f"  S2 {mouse} base={s2_rows[-1]['base']:.3f} fuse={s2_rows[-1]['fuse']:.3f} "
            f"Δ={s2_rows[-1]['delta']:+.3f} z={s2_rows[-1]['z']:+.2f}")

        # S1 open-set
        items = [it for it in proto["val_s1"] if it["mouse"] == mouse]
        assert len(items) == 340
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
            soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64), yt, bin_pics, memo, n_workers=1
        )
        with torch.no_grad():
            Zp = sp(torch.from_numpy(Zq).to(device)).cpu().numpy()
        pred_os = (Zp @ G_all.T).argmax(1).astype(np.int64)
        ocf_os = eval_ocf_closed_bank(pred_os, yt, bin_pics, memo, n_workers=1)
        boot = paired_sample_bootstrap_z(ocf_os, ocf_b)
        s1_rows.append(
            {
                "mouse": mouse,
                "base_closed": float(ocf_b.mean()),
                "open_nn": float(ocf_os.mean()),
                "delta": float(ocf_os.mean() - ocf_b.mean()),
                "z": float(boot["z"]),
            }
        )
        log(f"  S1 {mouse} closed={s1_rows[-1]['base_closed']:.3f} osNN={s1_rows[-1]['open_nn']:.3f} "
            f"Δ={s1_rows[-1]['delta']:+.3f} z={s1_rows[-1]['z']:+.2f}")
        memo.save()

    f0_s2 = [3.229, 0.454]
    f0_s1 = [31.964 - 20.642, 25.614 - 19.893]  # from F0 console osNN - base
    keep_s2 = bool(
        all(r["delta"] >= 0.30 for r in s2_rows)
        and all(r["z"] >= 2.5 for r in s2_rows)
        and all(d >= 0.30 for d in f0_s2)
    )
    keep_s1 = bool(
        all(r["delta"] >= 0.50 for r in s1_rows)
        and all(r["z"] >= 2.5 for r in s1_rows)
        and all(d >= 0.50 for d in f0_s1)
    )
    summary = {
        "exp": "b3_contrastive_f1",
        "fold": FOLD,
        "allow_kaggle_submit": False,
        "s2": s2_rows,
        "s1": s1_rows,
        "keep_s2": keep_s2,
        "keep_s1_open_nn": keep_s1,
        "f0_s2_deltas": f0_s2,
        "f0_s1_os_deltas": f0_s1,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== B3 Fold-1 ===")
    for r in s2_rows:
        print(f"S2/{r['mouse']} Δ={r['delta']:+.3f} z={r['z']:+.2f}")
    for r in s1_rows:
        print(f"S1/{r['mouse']} osNN Δ={r['delta']:+.3f} z={r['z']:+.2f} os={r['open_nn']:.2f}")
    print(f"KEEP_S2={keep_s2} KEEP_S1_openNN={keep_s1}")
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
