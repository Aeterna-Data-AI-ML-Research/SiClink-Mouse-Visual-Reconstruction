#!/usr/bin/env python3
"""D2: Session-invariant latent via gradient reversal (Fold-0 Val-S2/S3).

Train residual adapter with CE + λ * session-adversarial loss (GRL).
Distinct from C1 feature Procrustes (killed). Full Val-S2/S3.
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
from torch.utils.data import DataLoader, TensorDataset

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, pool, soft_mbr
from siclink.exp03_model import ResidualAdapter, adapter_logits, soft_clip_np, train_residual_adapter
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

OUT = ROOT / "runs" / "d2_session_invariant_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 12, 0
ADV_EPOCHS, BS, LR, LAMS = 16, 512, 2e-3, (0.1, 0.3, 1.0)
EXPECTED = {"S2": 2408, "S3": 7224}
PROMOTE_DELTA = 0.50


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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


class _GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def grl(x, lam):
    return _GRL.apply(x, lam)


def train_invariant(Zw, y, sessions, targets_emb, device, lam: float):
    torch.manual_seed(SEED)
    classes = np.unique(y)
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in y], np.int64)
    sess_ids = sorted(set(sessions))
    s2i = {s: i for i, s in enumerate(sess_ids)}
    si = np.array([s2i[s] for s in sessions], np.int64)

    proto = torch.from_numpy(targets_emb[classes]).to(device)
    model = ResidualAdapter(in_dim=Zw.shape[1], d_emb=targets_emb.shape[1]).to(device)
    sess_head = nn.Sequential(
        nn.Linear(targets_emb.shape[1], 128), nn.GELU(), nn.Linear(128, len(sess_ids))
    ).to(device)
    opt = torch.optim.AdamW(
        list(model.parameters()) + list(sess_head.parameters()), lr=LR, weight_decay=2e-2
    )
    ds = TensorDataset(
        torch.from_numpy(Zw.astype(np.float32)),
        torch.from_numpy(yi),
        torch.from_numpy(si),
    )
    loader = DataLoader(ds, batch_size=BS, shuffle=True, drop_last=len(ds) > BS)
    losses = []
    for ep in range(ADV_EPOCHS):
        # schedule λ
        p = ep / max(ADV_EPOCHS - 1, 1)
        lam_t = float(lam) * (2.0 / (1.0 + np.exp(-10 * p)) - 1.0)
        total, steps = 0.0, 0
        model.train()
        for xb, yb, sb in loader:
            xb, yb, sb = xb.to(device), yb.to(device), sb.to(device)
            out = model(xb, prototypes=proto)
            ce = F.cross_entropy(out["logits"], yb, label_smoothing=0.05)
            adv = F.cross_entropy(sess_head(grl(out["z"], lam_t)), sb)
            loss = ce + adv
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
            steps += 1
        losses.append(total / max(steps, 1))
        if ep % 4 == 0 or ep == ADV_EPOCHS - 1:
            log(f"    lam={lam} ep{ep} loss={losses[-1]:.4f} lam_t={lam_t:.3f}")
    model.eval()
    return model, classes, proto, losses


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"D2 session-invariant Fold-0 device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    Gfeat = np.asarray(Gfeat, np.float32)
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

        Xrg, y, sess = explode(rg, fit)
        Xcz, _, sess_cz = explode(cz, fit)
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        Zw = embed_whitened(st, Xrg)
        Zw_cz = embed_whitened(st_cz, Xcz)

        m_rg, classes, p_rg = train_residual_adapter(
            Zw, y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        m_cz, _, p_cz = train_residual_adapter(
            Zw_cz, y, Gfeat, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
        )

        inv_models = {}
        for lam in LAMS:
            log(f"  train invariant λ={lam}")
            inv_models[lam] = train_invariant(Zw, y, sess, Gfeat, device, lam)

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

            def score(m1, m2, p1, p2, cls):
                L = blend(
                    [adapter_logits(m1, Zq, p1, device), adapter_logits(m2, Zqc, p2, device), Zq @ st["centroids_n"].T],
                    W_3VIEW,
                )
                Zi = prepare_Zi(L)
                pred = soft_mbr(Zi, cls, S, tau=TAU, top_m=TOP_M, K=64)
                return float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())

            m_b = score(m_rg, m_cz, p_rg, p_cz, classes)
            best = {"arm": "base", "ocf": m_b, "delta": 0.0}
            for lam, (mi, cls_i, pi, _) in inv_models.items():
                # fuse invariant RG with baseline CZ
                m = score(mi, m_cz, pi, p_cz, cls_i)
                d = m - m_b
                if d > best["delta"]:
                    best = {"arm": f"inv_lam{lam}", "ocf": m, "delta": d}
            row = {
                "slot": f"{tname}/{mouse}",
                "base": m_b,
                "best_arm": best["arm"],
                "best_ocf": best["ocf"],
                "delta": best["delta"],
            }
            rows.append(row)
            log(f"  {tname}/{mouse} base={m_b:.3f} best={best['arm']} OCF={best['ocf']:.3f} Δ={best['delta']:+.3f}")
        memo.save()

    promote = {}
    for tname in ("S2", "S3"):
        ds = [r["delta"] for r in rows if r["slot"].startswith(tname)]
        promote[tname] = bool(all(d >= PROMOTE_DELTA for d in ds))
        log(f"TASK {tname} promote={promote[tname]} deltas={ds}")

    summary = {
        "exp": "d2_session_invariant_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "promote_delta": PROMOTE_DELTA,
        "rows": rows,
        "promote": promote,
        "elapsed_s": time.perf_counter() - t0,
        "note": "LOCAL CV only; not LB",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== D2 session-invariant Fold-0 (LOCAL) ===")
    for r in rows:
        print(f"{r['slot']:12s} base={r['base']:.2f} best={r['best_ocf']:.2f} Δ={r['delta']:+.3f}")
    print(f"promote={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
