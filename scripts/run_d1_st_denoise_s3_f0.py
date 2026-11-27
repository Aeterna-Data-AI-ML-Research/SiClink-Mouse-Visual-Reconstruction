#!/usr/bin/env python3
"""D1: Single-trial → multi-trial feature denoise (Fold-0 Val-S3).

Train MLP: one trial feature → Huber/mean pool of sibling trials (same mouse,
session, glyph) from train_fit. Apply to Val-S3 single trials before whitened
3-view soft-MBR. Attacks S3 ranking noise (oracle median GT rank 115–178).

Full n=7224 both mice. ALLOW_KAGGLE_SUBMIT=False. No lock overwrite.
Distinct from B5 (attn CE overfit) and MT→ST distill (killed): here ST→MT
feature regression, then same retrieval stack.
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

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, pool, soft_mbr
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, huber_pool_trials, row_zscore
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

OUT = ROOT / "runs" / "d1_st_denoise_s3_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
DEN_EP, BS, LR = 25, 512, 1e-3
EXPECTED_S3 = 7224
PROMOTE_DELTA = 0.50  # multi-point bar for S3 feasibility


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


class DenoiseMLP(nn.Module):
    def __init__(self, d: int, hidden: int = 1024):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
        )

    def forward(self, x):
        return x + self.net(x)  # residual denoise


def build_st_mt_pairs(cache, fit_items):
    """Each member vs Huber/mean of other members in the same fit item."""
    xs, ys = [], []
    for it in fit_items:
        feats = [cache[m.block_key][m.sample_index] for m in it["members"]]
        if len(feats) < 2:
            continue
        stack = np.stack(feats, 0)
        for i in range(len(feats)):
            others = np.concatenate([stack[:i], stack[i + 1 :]], 0)
            if len(others) > 1:
                tgt = huber_pool_trials(list(others))
            else:
                tgt = others[0]
            xs.append(feats[i])
            ys.append(tgt)
    if not xs:
        return np.zeros((0, 1), np.float32), np.zeros((0, 1), np.float32)
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32)


def train_denoise(X, Y, device):
    torch.manual_seed(SEED)
    d = X.shape[1]
    model = DenoiseMLP(d).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy(Y)
    n = len(X)
    losses = []
    for ep in range(DEN_EP):
        perm = torch.randperm(n)
        total, steps = 0.0, 0
        for i in range(0, n, BS):
            idx = perm[i : i + BS]
            if len(idx) < 8:
                continue
            pred = model(Xt[idx].to(device))
            loss = F.smooth_l1_loss(pred, Yt[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            steps += 1
        losses.append(total / max(steps, 1))
        if ep % 5 == 0 or ep == DEN_EP - 1:
            log(f"    denoise ep{ep} loss={losses[-1]:.5f}")
    assert losses[-1] < losses[0] - 1e-4, f"denoise loss not ↓ {losses[0]}→{losses[-1]}"
    model.eval()
    return model, losses


@torch.no_grad()
def apply_denoise(model, X, device, bs=1024):
    outs = []
    for i in range(0, len(X), bs):
        outs.append(model(torch.from_numpy(X[i : i + bs]).to(device)).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"D1 ST→MT denoise Val-S3 Fold-0 device={device}")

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
        val = [it for it in proto["val_s3"] if it["mouse"] == mouse]
        assert len(val) == EXPECTED_S3, (mouse, len(val))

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
        model_rg, classes, p_rg = train_residual_adapter(
            embed_whitened(st, Xrg), y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        model_cz, _, p_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, Gfeat, device=device,
            epochs=max(6, EPOCHS // 2), seed=SEED,
        )

        yt = np.array([int(it["target"]) for it in val], np.int64)
        # Val-S3: single trial, no huber
        Xr = np.stack([pool(rg, it, huber=False) for it in val]).astype(np.float32)
        Xc = np.stack([pool(cz, it, huber=False) for it in val]).astype(np.float32)

        def score(Xr_, Xc_):
            Zq = embed_whitened(st, Xr_)
            Zqc = embed_whitened(st_cz, Xc_)
            L = blend(
                [
                    adapter_logits(model_rg, Zq, p_rg, device),
                    adapter_logits(model_cz, Zqc, p_cz, device),
                    Zq @ st["centroids_n"].T,
                ],
                W_3VIEW,
            )
            Zi = prepare_Zi(L)
            pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
            return float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())

        m_b = score(Xr, Xc)

        Xtr, Ytr = build_st_mt_pairs(rg, fit)
        Xtc, Ytc = build_st_mt_pairs(cz, fit)
        log(f"  denoise pairs rg={len(Xtr)} cz={len(Xtc)} dim={Xtr.shape[1]}")
        den_rg, loss_rg = train_denoise(Xtr, Ytr, device)
        den_cz, loss_cz = train_denoise(Xtc, Ytc, device)

        Xr_d = apply_denoise(den_rg, Xr, device)
        Xc_d = apply_denoise(den_cz, Xc, device)
        m_d = score(Xr_d, Xc_d)
        # also denoise-only RG
        m_dr = score(Xr_d, Xc)
        best = max(
            [("denoise_both", m_d), ("denoise_rg_only", m_dr)],
            key=lambda t: t[1],
        )
        row = {
            "mouse": mouse,
            "n_val": int(len(yt)),
            "base": m_b,
            "denoise_both": m_d,
            "denoise_rg_only": m_dr,
            "best_arm": best[0],
            "best_ocf": best[1],
            "delta": best[1] - m_b,
            "loss_rg0": loss_rg[0],
            "loss_rg_last": loss_rg[-1],
            "n_pairs": int(len(Xtr)),
        }
        rows.append(row)
        log(
            f"  {mouse}/S3 base={m_b:.3f} denoise={m_d:.3f}/{m_dr:.3f} "
            f"best={best[0]} Δ={row['delta']:+.3f}"
        )
        memo.save()

    promote = bool(all(r["delta"] >= PROMOTE_DELTA for r in rows))
    summary = {
        "exp": "d1_st_denoise_s3_f0",
        "fold": 0,
        "task": "S3",
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "promote_delta": PROMOTE_DELTA,
        "rows": rows,
        "promote_fold1": promote,
        "elapsed_s": time.perf_counter() - t0,
        "note": "LOCAL CV only; not LB",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== D1 ST→MT denoise Fold-0 Val-S3 (LOCAL) ===")
    for r in rows:
        print(f"{r['mouse']} base={r['base']:.2f} best={r['best_ocf']:.2f} Δ={r['delta']:+.3f}")
    print(f"promote_fold1={promote} thr={PROMOTE_DELTA} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
