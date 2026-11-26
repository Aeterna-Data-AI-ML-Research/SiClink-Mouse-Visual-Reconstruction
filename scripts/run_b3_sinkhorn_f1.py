#!/usr/bin/env python3
"""B3∘Sinkhorn Fold-1 vs sinkhorn_only on Val-S2 (both mice).

F0: Δ=+3.14/+0.51. KEEP if F1 Δ≥+0.30 z≥2.5 both mice.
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

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, pool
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

OUT = ROOT / "runs" / "b3_sinkhorn_f1"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TOP_M, EPOCHS, SEED = 0.25, 32, 8, 0
ALPHA, TEMP, CONTRAST_EP, BS, LR = 1.0, 0.07, 12, 512, 1e-3
TAU_SK, N_SK = 0.5, 20
F0_DELTAS = [3.143, 0.511]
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


def sinkhorn_knopp(L, tau=TAU_SK, n_iters=N_SK):
    M = L / max(tau, 1e-6)
    M = M - M.max(1, keepdims=True)
    P = np.exp(M)
    P /= P.sum(1, keepdims=True).clip(1e-12)
    for _ in range(n_iters):
        P /= P.sum(0, keepdims=True).clip(1e-12)
        P /= P.sum(1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def sinkhorn_ocf(Zi, classes, yt, S, bin_pics, memo):
    P = sinkhorn_knopp(Zi)
    classes = np.asarray(classes, np.int64)
    N = len(Zi)
    top = np.argpartition(-Zi, min(TOP_M, Zi.shape[1] - 1), 1)[:, :TOP_M]
    cand = np.argpartition(-Zi, min(64, Zi.shape[1] - 1), 1)[:, :64]
    pred = np.empty(N, np.int64)
    rows = np.arange(N)[:, None]
    post = P[rows, top]
    post /= post.sum(1, keepdims=True).clip(1e-8)
    for i in range(N):
        t_ids, c_ids = classes[top[i]], classes[cand[i]]
        pred[i] = int(c_ids[int(np.argmax(S[np.ix_(c_ids, t_ids)] @ post[i]))])
    return eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1)


class Proj(nn.Module):
    def __init__(self, din, dout=256):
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
    for _ in range(CONTRAST_EP):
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
    log(f"B3∘Sinkhorn Fold-{FOLD} vs sinkhorn_only")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=device)
    Gfeat = np.asarray(Gfeat, dtype=np.float32)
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
            Zw, y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        model_cz, _, p_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, Gfeat, device=device,
            epochs=max(6, EPOCHS // 2), seed=SEED,
        )
        sp, Gemb = train_contrastive(Zw, y, Gfeat, device)
        Gn = Gemb[classes]
        Gn = Gn / (np.linalg.norm(Gn, axis=1, keepdims=True) + 1e-8)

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
        with torch.no_grad():
            Zp = sp(torch.from_numpy(Zq).to(device)).cpu().numpy()
        Zi_f = row_zscore(Zi) + ALPHA * row_zscore(Zp @ Gn.T)

        ocf_sk = sinkhorn_ocf(Zi, classes, yt, S, bin_pics, memo)
        ocf_b3 = sinkhorn_ocf(Zi_f, classes, yt, S, bin_pics, memo)
        boot = paired_sample_bootstrap_z(ocf_b3, ocf_sk)
        row = {
            "mouse": mouse,
            "sinkhorn_only": float(ocf_sk.mean()),
            "b3_sinkhorn": float(ocf_b3.mean()),
            "delta": float(ocf_b3.mean() - ocf_sk.mean()),
            "z": float(boot["z"]),
        }
        rows.append(row)
        log(
            f"  {mouse} sk={row['sinkhorn_only']:.3f} b3∘sk={row['b3_sinkhorn']:.3f} "
            f"Δ={row['delta']:+.3f} z={row['z']:+.2f}"
        )
        memo.save()

    d1 = [r["delta"] for r in rows]
    z1 = [r["z"] for r in rows]
    keep = bool(
        all(d >= 0.30 for d in d1)
        and all(z >= 2.5 for z in z1)
        and all(d >= 0.30 for d in F0_DELTAS)
        and all(d > 0 for d in F0_DELTAS + d1)
    )
    summary = {
        "exp": "b3_sinkhorn_f1",
        "fold": FOLD,
        "tag": "TRANSDUCTIVE",
        "allow_kaggle_submit": False,
        "comparator": "sinkhorn_only",
        "rows": rows,
        "f0_deltas": F0_DELTAS,
        "KEEP": keep,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== B3∘Sinkhorn Fold-1 ===")
    for r in rows:
        print(
            f"{r['mouse']}: sk={r['sinkhorn_only']:.2f} b3∘sk={r['b3_sinkhorn']:.2f} "
            f"Δ={r['delta']:+.3f} z={r['z']:+.2f}"
        )
    print(f"f0_deltas={F0_DELTAS} KEEP={keep} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
