#!/usr/bin/env python3
"""Resume exp14 mice2 Val-S3 only; merge mice1 from console.log."""
from __future__ import annotations

import json
import os
import re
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

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, pool, soft_mbr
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

OUT = ROOT / "runs" / "exp14_mt_distill_s3_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
T_DISTILL, ALPHA_KL, STUDENT_EPOCHS = 2.0, 1.0, 12
N_S3 = 7224


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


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


class StudentHead(nn.Module):
    def __init__(self, d_in, n_classes, hidden=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.net(x)


def main():
    device = torch.device("cpu")
    log("resume exp14 mice2 only (n_workers=1)")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0)
    mouse = "mice2"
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
    model_rg, classes, p_rg = train_residual_adapter(
        embed_whitened(st, Xrg), y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
    )
    c2i = {int(c): i for i, c in enumerate(classes)}

    def fused(Zq, Zqc):
        return blend(
            [
                adapter_logits(model_rg, Zq, p_rg, device),
                adapter_logits(model_cz, Zqc, p_cz, device),
                Zq @ st["centroids_n"].T,
            ],
            W,
        )

    Xr = np.stack([pool(rg, it, huber=True) for it in fit]).astype(np.float32)
    Xc = np.stack([pool(cz, it, huber=True) for it in fit]).astype(np.float32)
    L_teach = fused(embed_whitened(st, Xr), embed_whitened(st_cz, Xc))
    Zq_st = embed_whitened(st, np.stack([pool(rg, it, huber=False) for it in fit]).astype(np.float32))
    y_idx = np.array([c2i[int(it["target"])] for it in fit], np.int64)
    torch.manual_seed(SEED)
    student = StudentHead(Zq_st.shape[1], len(classes)).to(device)
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-4)
    X = torch.tensor(Zq_st, device=device)
    y_t = torch.tensor(y_idx, device=device)
    soft_t = F.softmax(torch.tensor(L_teach, device=device) / T_DISTILL, dim=1)
    n = len(X)
    student.train()
    for _ep in range(STUDENT_EPOCHS):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, 512):
            idx = perm[i : i + 512]
            logits = student(X[idx])
            loss = F.cross_entropy(logits, y_t[idx]) + ALPHA_KL * (T_DISTILL**2) * F.kl_div(
                F.log_softmax(logits / T_DISTILL, dim=1), soft_t[idx], reduction="batchmean"
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    items = [it for it in proto["val_s3"] if it["mouse"] == mouse]
    assert len(items) == N_S3
    Zq = embed_whitened(st, np.stack([pool(rg, it, huber=False) for it in items]).astype(np.float32))
    Zqc = embed_whitened(st_cz, np.stack([pool(cz, it, huber=False) for it in items]).astype(np.float32))
    yt = np.array([int(it["target"]) for it in items], np.int64)
    L_base = fused(Zq, Zqc)
    Zi_b = prepare_Zi(L_base)
    pred_b = soft_mbr(Zi_b, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf_b = eval_ocf_closed_bank(pred_b, yt, bin_pics, memo, n_workers=1)
    m_b = float(ocf_b.mean())
    student.eval()
    Ls = []
    with torch.no_grad():
        Xt = torch.tensor(Zq, device=device)
        for i in range(0, len(Xt), 1024):
            Ls.append(student(Xt[i : i + 1024]).cpu().numpy())
    L_s = np.concatenate(Ls, 0).astype(np.float32)
    Zi_s = prepare_Zi(L_s)
    pred_s = soft_mbr(Zi_s, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf_s = eval_ocf_closed_bank(pred_s, yt, bin_pics, memo, n_workers=1)
    m_s = float(ocf_s.mean())
    Zi_f = 0.5 * row_zscore(Zi_b) + 0.5 * row_zscore(Zi_s)
    pred_f = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf_f = eval_ocf_closed_bank(pred_f, yt, bin_pics, memo, n_workers=1)
    m_f = float(ocf_f.mean())
    log(f"mice2 base={m_b:.3f} student={m_s:.3f} (Δ={m_s-m_b:+.3f}) fuse={m_f:.3f} (Δ={m_f-m_b:+.3f})")

    text = (OUT / "console.log").read_text()
    m = re.search(
        r"mice1 base=([0-9.]+) student=([0-9.]+) \(Δ=([+\-0-9.]+)\) fuse=([0-9.]+) \(Δ=([+\-0-9.]+)\)",
        text,
    )
    rows = [
        {
            "mouse": "mice1",
            "base": float(m.group(1)),
            "student": float(m.group(2)),
            "fuse": float(m.group(4)),
            "delta_student": float(m.group(3)),
            "delta_fuse": float(m.group(5)),
            "n": N_S3,
        },
        {
            "mouse": "mice2",
            "base": m_b,
            "student": m_s,
            "fuse": m_f,
            "delta_student": m_s - m_b,
            "delta_fuse": m_f - m_b,
            "n": N_S3,
        },
    ]
    gate = all(r["delta_fuse"] >= 0.30 for r in rows) or all(r["delta_student"] >= 0.30 for r in rows)
    summary = {
        "exp": "exp14_mt_distill_s3_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "champion": "exp10_mt_s2_sinkhorn",
        "rows": rows,
        "mean_delta_student": float(np.mean([r["delta_student"] for r in rows])),
        "mean_delta_fuse": float(np.mean([r["delta_fuse"] for r in rows])),
        "gate_plus_0_30_both": gate,
        "promote_fold1": gate,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== exp14 R4 Fold-0 Val-S3 ===")
    for r in rows:
        print(
            f"{r['mouse']}: base={r['base']:.2f} student={r['student']:.2f} fuse={r['fuse']:.2f} | "
            f"Δs={r['delta_student']:+.3f} Δf={r['delta_fuse']:+.3f}"
        )
    print(f"promote_Fold1={gate} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
