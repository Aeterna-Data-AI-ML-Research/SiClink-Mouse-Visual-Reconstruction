#!/usr/bin/env python3
"""B3: Contour-contrastive spike↔glyph bi-encoder (Fold-0 Val-S2/S1).

InfoNCE: whitened spike Z → proj; glyph = contour-PCA. Retrieve by cosine.
Fuse logits with discriminative 3-view Zi. Not ImageNet CLIP (Engine2 killed).
CPU. ALLOW_KAGGLE_SUBMIT=False. No lock overwrite.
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

OUT = ROOT / "runs" / "b3_contour_contrastive_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
CONTRAST_EP, BS, LR, TEMP = 12, 512, 1e-3, 0.07
ALPHA_GRID = (0.25, 0.5, 1.0)
D_PROJ = 256
EXPECTED = {"S1": 340, "S2": 2408}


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
        self.net = nn.Sequential(
            nn.Linear(din, dout),
            nn.GELU(),
            nn.Linear(dout, dout),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def train_contrastive(Zw, y, G_all, device):
    """Zw (N,D), y glyph ids, G_all (2748, Dg)."""
    torch.manual_seed(SEED)
    sp = Proj(Zw.shape[1]).to(device)
    gp = Proj(G_all.shape[1]).to(device)
    opt = torch.optim.AdamW(list(sp.parameters()) + list(gp.parameters()), lr=LR, weight_decay=1e-2)
    X = torch.from_numpy(Zw.astype(np.float32))
    yg = torch.from_numpy(y.astype(np.int64))
    G = torch.from_numpy(G_all.astype(np.float32)).to(device)
    n = len(X)
    for ep in range(CONTRAST_EP):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, BS):
            idx = perm[i : i + BS]
            if len(idx) < 8:
                continue
            zs = sp(X[idx].to(device))
            gg = gp(G[yg[idx]])
            logits = zs @ gg.T / TEMP
            labels = torch.arange(len(idx), device=device)
            loss = F.cross_entropy(logits, labels)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
        if ep % 4 == 0 or ep == CONTRAST_EP - 1:
            log(f"    contrast ep{ep} loss={total / max(n // BS, 1):.4f}")
    with torch.no_grad():
        Gemb = gp(G).cpu().numpy().astype(np.float32)
    return sp, Gemb


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log("B3 contour-contrastive Fold-0 device=cpu")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=device)
    Gfeat = np.asarray(Gfeat, dtype=np.float32)
    targets_full = Gfeat
    proto = build_fold_protocol(root, fold=0)

    results = {}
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
        log("  contrastive…")
        sp, Gemb = train_contrastive(Zw, y, Gfeat, device)
        # bank logits for classes: query proj @ Gemb[classes].T
        G_cls = Gemb[classes]
        Gn = G_cls / (np.linalg.norm(G_cls, axis=1, keepdims=True) + 1e-8)

        results[mouse] = {}
        for tname, key, huber in (("S2", "val_s2", True), ("S1", "val_s1", True)):
            items = [it for it in proto[key] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[tname]
            Xr = np.stack([pool(rg, it, huber=huber) for it in items]).astype(np.float32)
            Xc = np.stack([pool(cz, it, huber=huber) for it in items]).astype(np.float32)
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

            with torch.no_grad():
                Zp = sp(torch.from_numpy(Zq).to(device)).cpu().numpy()
            L_c = Zp @ Gn.T
            # open-set S1: also full-bank NN
            if tname == "S1":
                G_all = Gemb / (np.linalg.norm(Gemb, axis=1, keepdims=True) + 1e-8)
                pred_os = (Zp @ G_all.T).argmax(1).astype(np.int64)
                m_os = float(eval_ocf_closed_bank(pred_os, yt, bin_pics, memo, n_workers=1).mean())
            else:
                m_os = None

            pred_c = soft_mbr(row_zscore(L_c), classes, S, tau=TAU, top_m=TOP_M, K=64)
            m_c = float(eval_ocf_closed_bank(pred_c, yt, bin_pics, memo, n_workers=1).mean())
            best = {"arm": "contrast_only", "ocf": m_c, "delta": m_c - m_b}
            for a in ALPHA_GRID:
                Zi_f = row_zscore(Zi) + float(a) * row_zscore(L_c)
                pred = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
                m = float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())
                d = m - m_b
                if d > best["delta"]:
                    best = {"arm": f"fuse_a{a}", "ocf": m, "delta": d}
            slot = {"base": m_b, "contrast_only": m_c, "best": best, "open_set_nn": m_os}
            results[mouse][tname] = slot
            extra = f" osNN={m_os:.3f}" if m_os is not None else ""
            log(
                f"  {mouse}/{tname} base={m_b:.3f} contrast={m_c:.3f} "
                f"best={best['arm']} OCF={best['ocf']:.3f} Δ={best['delta']:+.3f}{extra}"
            )
        memo.save()

    promote = {}
    rows = []
    for tname in ("S2", "S1"):
        ds = []
        for mouse in ("mice1", "mice2"):
            sc = results[mouse][tname]
            ds.append(sc["best"]["delta"])
            rows.append(
                {
                    "slot": f"{tname}/{mouse}",
                    "base": sc["base"],
                    "contrast": sc["contrast_only"],
                    "best_arm": sc["best"]["arm"],
                    "best_ocf": sc["best"]["ocf"],
                    "delta": sc["best"]["delta"],
                    "open_set_nn": sc["open_set_nn"],
                }
            )
        thr = 0.30 if tname == "S2" else 0.50
        promote[tname] = bool(all(d >= thr for d in ds))
        log(f"TASK {tname} promote={promote[tname]} thr={thr} meanΔ={float(np.mean(ds)):+.3f}")

    summary = {
        "exp": "b3_contour_contrastive_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "rows": rows,
        "promote": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== B3 contour-contrastive Fold-0 ===")
    for r in rows:
        print(
            f"{r['slot']:12s} base={r['base']:.2f} contrast={r['contrast']:.2f} "
            f"{r['best_arm']}={r['best_ocf']:.2f} Δ={r['delta']:+.3f}"
        )
    print(f"promote={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
