#!/usr/bin/env python3
"""exp14 / R4: Multi-trial teacher → single-trial student on Val-S3 (Fold-0 full).

Teacher: Huber-pooled multi-trial train embeddings (OOF-safe: leave-one-member-out
when scoring a train trial). Student: single-trial → soft KL + supervised CE on
adapter logits vs teacher soft labels; eval on Val-S3 (n=7224/mouse).

INDUCTIVE. Gate: Δ≥+0.30 vs same-pack single-trial base, both mice F0.
ALLOW_KAGGLE_SUBMIT=False. CPU. No packaging.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    PYTHONUNBUFFERED="1",
)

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
from siclink.ocf_approx import softmax_np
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
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
N_S3 = 7224
T_DISTILL, ALPHA_KL = 2.0, 1.0
STUDENT_EPOCHS = 12


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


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
    return dict(
        rg=rg, cz=cz, st=st, st_cz=st_cz, fit=fit,
        model_rg=model_rg, model_cz=model_cz, p_rg=p_rg, p_cz=p_cz, classes=classes,
    )


def fused_logits(pack, Zq, Zqc, device):
    Lrg = adapter_logits(pack["model_rg"], Zq, pack["p_rg"], device)
    Lcz = adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device)
    Llda = Zq @ pack["st"]["centroids_n"].T
    return blend([Lrg, Lcz, Llda], W_3VIEW)


class StudentHead(nn.Module):
    """Light MLP on whitened RG features → class logits (same C as teacher)."""

    def __init__(self, d_in: int, n_classes: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def teacher_soft_from_pool(pack, items_train_like, device):
    """Multi-trial Huber pool → teacher fused logits (for distillation targets)."""
    Xr = np.stack([pool(pack["rg"], it, huber=True) for it in items_train_like]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=True) for it in items_train_like]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    return fused_logits(pack, Zq, Zqc, device)


def single_trial_features(pack, items):
    Xr = np.stack([pool(pack["rg"], it, huber=False) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=False) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    yt = np.array([int(it["target"]) for it in items], np.int64)
    return Zq, Zqc, yt


def train_student(Z_st, y_idx, L_teacher, n_classes, device):
    """KL(teacher∥student) + CE. Teacher logits already fused."""
    torch.manual_seed(SEED)
    model = StudentHead(Z_st.shape[1], n_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    X = torch.tensor(Z_st, device=device)
    y = torch.tensor(y_idx, device=device, dtype=torch.long)
    Lt = torch.tensor(L_teacher, device=device)
    soft_t = F.softmax(Lt / T_DISTILL, dim=1)
    bs = 512
    n = len(X)
    model.train()
    for ep in range(STUDENT_EPOCHS):
        perm = torch.randperm(n, device=device)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            logits = model(X[idx])
            loss_ce = F.cross_entropy(logits, y[idx])
            log_p = F.log_softmax(logits / T_DISTILL, dim=1)
            loss_kl = F.kl_div(log_p, soft_t[idx], reduction="batchmean") * (T_DISTILL**2)
            loss = loss_ce + ALPHA_KL * loss_kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)
        if ep % 4 == 0 or ep == STUDENT_EPOCHS - 1:
            log(f"    student ep{ep} loss={total/n:.4f}")
    model.eval()
    return model


@torch.no_grad()
def student_logits(model, Z, device):
    model.eval()
    outs = []
    X = torch.tensor(Z, device=device)
    for i in range(0, len(X), 1024):
        outs.append(model(X[i : i + 1024]).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log(f"exp14 MT→ST distill Val-S3 Fold-0 device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0)

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"TRAIN teacher pack {mouse}…")
        pack = build_pack(proto, mouse, targets, device)
        classes = pack["classes"]
        c2i = {int(c): i for i, c in enumerate(classes)}

        # Teacher soft labels on train_fit via multi-trial Huber pool
        fit = pack["fit"]
        L_teach = teacher_soft_from_pool(pack, fit, device)
        # Student inputs: single-trial (no huber) on same fit items
        Zq_st, Zqc_st, y_fit = single_trial_features(pack, fit)
        y_idx = np.array([c2i[int(t)] for t in y_fit], np.int64)
        log(f"  distill n={len(y_idx)} C={len(classes)}")
        student = train_student(Zq_st, y_idx, L_teach, len(classes), device)

        # Val-S3
        items = [it for it in proto["val_s3"] if it["mouse"] == mouse]
        assert len(items) == N_S3
        Zq, Zqc, yt = single_trial_features(pack, items)

        # Base: teacher pack single-trial fused → soft_mbr
        L_base = fused_logits(pack, Zq, Zqc, device)
        Zi_b = prepare_Zi(L_base)
        pred_b = soft_mbr(Zi_b, classes, S, tau=TAU, top_m=TOP_M, K=64)
        ocf_b = eval_ocf_closed_bank(pred_b, yt, bin_pics, memo, n_workers=4)
        m_b = float(ocf_b.mean())

        # Student logits → prepare_Zi soft_mbr
        L_s = student_logits(student, Zq, device)
        Zi_s = prepare_Zi(L_s)
        pred_s = soft_mbr(Zi_s, classes, S, tau=TAU, top_m=TOP_M, K=64)
        ocf_s = eval_ocf_closed_bank(pred_s, yt, bin_pics, memo, n_workers=4)
        m_s = float(ocf_s.mean())

        # Fuse 0.5 teacher + 0.5 student
        Zi_f = 0.5 * row_zscore(Zi_b) + 0.5 * row_zscore(Zi_s)
        pred_f = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
        ocf_f = eval_ocf_closed_bank(pred_f, yt, bin_pics, memo, n_workers=4)
        m_f = float(ocf_f.mean())

        row = dict(
            mouse=mouse,
            n=N_S3,
            base=m_b,
            student=m_s,
            fuse=m_f,
            delta_student=m_s - m_b,
            delta_fuse=m_f - m_b,
        )
        rows.append(row)
        log(
            f"  {mouse} base={m_b:.3f} student={m_s:.3f} (Δ={m_s-m_b:+.3f}) "
            f"fuse={m_f:.3f} (Δ={m_f-m_b:+.3f})"
        )
        memo.save()

    mean_d_s = float(np.mean([r["delta_student"] for r in rows]))
    mean_d_f = float(np.mean([r["delta_fuse"] for r in rows]))
    gate = all(r["delta_fuse"] >= 0.30 for r in rows) or all(r["delta_student"] >= 0.30 for r in rows)
    summary = dict(
        exp="exp14_mt_distill_s3_f0",
        fold=0,
        allow_kaggle_submit=False,
        champion="exp10_mt_s2_sinkhorn",
        rows=rows,
        mean_delta_student=mean_d_s,
        mean_delta_fuse=mean_d_f,
        gate_plus_0_30_both=gate,
        promote_fold1=gate,
        elapsed_s=time.perf_counter() - t0,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== exp14 R4 Fold-0 Val-S3 ===")
    for r in rows:
        print(
            f"{r['mouse']}: base={r['base']:.2f} student={r['student']:.2f} "
            f"fuse={r['fuse']:.2f} | Δs={r['delta_student']:+.3f} Δf={r['delta_fuse']:+.3f}"
        )
    print(f"mean Δ student={mean_d_s:+.3f} fuse={mean_d_f:+.3f} promote_Fold1={gate}")
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
