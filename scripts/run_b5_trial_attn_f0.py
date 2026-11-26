#!/usr/bin/env python3
"""B5: Learned multi-trial attention pool vs Huber (Fold-0 Val-S2).

Per-sample trials → small MLP scores → softmax pool → whitened 3-view Zi soft-MBR.
CPU/MPS. Full Val-S2. ALLOW_KAGGLE_SUBMIT=False. No lock overwrite.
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

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, soft_mbr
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

OUT = ROOT / "runs" / "b5_trial_attn_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
ATTN_EP, BS, LR = 12, 256, 1e-3
EXPECTED_S2 = 2408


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


class TrialAttn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.scorer = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, trials: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # trials (B,T,D), mask (B,T) True=valid
        scores = self.scorer(trials).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        w = torch.softmax(scores, dim=1)
        return (w.unsqueeze(-1) * trials).sum(1)


def member_feats(cache, item):
    return [cache[m.block_key][m.sample_index] for m in item["members"]]


def pad_trials(list_of_lists, D):
    B = len(list_of_lists)
    T = max(len(xs) for xs in list_of_lists)
    T = max(T, 1)
    X = np.zeros((B, T, D), np.float32)
    M = np.zeros((B, T), dtype=bool)
    for i, xs in enumerate(list_of_lists):
        if not xs:
            continue
        arr = np.stack(xs, 0)
        t = arr.shape[0]
        X[i, :t] = arr
        M[i, :t] = True
    return X, M


def train_attn(X_trials, M, y, device):
    """Attend in raw feature space; returns pooled raw vectors for whitening."""
    torch.manual_seed(SEED)
    B, T, D = X_trials.shape
    attn = TrialAttn(D).to(device)
    # project pooled raw → class logits via a skinny bottleneck (not a linear proxy for B2)
    head = nn.Sequential(nn.Linear(D, 256), nn.GELU(), nn.Linear(256, len(np.unique(y)))).to(device)
    classes = np.unique(y)
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in y], np.int64)
    opt = torch.optim.AdamW(list(attn.parameters()) + list(head.parameters()), lr=LR, weight_decay=1e-2)
    Xt = torch.from_numpy(X_trials)
    Mt = torch.from_numpy(M)
    Yt = torch.from_numpy(yi)
    n = B
    losses = []
    for ep in range(ATTN_EP):
        perm = torch.randperm(n)
        total, steps = 0.0, 0
        for i in range(0, n, BS):
            idx = perm[i : i + BS]
            if len(idx) < 4:
                continue
            pooled = attn(Xt[idx].to(device), Mt[idx].to(device))
            loss = F.cross_entropy(head(pooled), Yt[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            steps += 1
        losses.append(total / max(steps, 1))
        if ep % 4 == 0 or ep == ATTN_EP - 1:
            log(f"    attn ep{ep} loss={losses[-1]:.4f}")
    return attn


@torch.no_grad()
def pool_attn(attn, list_of_lists, device):
    D = list_of_lists[0][0].shape[0]
    X, M = pad_trials(list_of_lists, D)
    return attn(torch.from_numpy(X).to(device), torch.from_numpy(M).to(device)).cpu().numpy()


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"B5 trial-attn Fold-0 device={device}")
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
        val = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        assert len(val) == EXPECTED_S2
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

        # Train attn on fit members as variable-length trial lists per glyph-group item
        # Use exploded singles as 1-trial items for train stability + grouped fit items
        fit_lists = [member_feats(rg, it) for it in fit]
        Xpad, Mpad = pad_trials(fit_lists, fit_lists[0][0].shape[0])
        y_fit = np.array([int(it["target"]) for it in fit], np.int64)
        attn = train_attn(Xpad, Mpad, y_fit, device)

        # Val: Huber baseline vs attn pool
        huber_rg = np.stack(
            [huber_pool_trials(member_feats(rg, it)) if len(it["members"]) > 1
             else member_feats(rg, it)[0] for it in val]
        ).astype(np.float32)
        huber_cz = np.stack(
            [huber_pool_trials(member_feats(cz, it)) if len(it["members"]) > 1
             else member_feats(cz, it)[0] for it in val]
        ).astype(np.float32)
        yt = np.array([int(it["target"]) for it in val], np.int64)

        def score_pool(Xr, Xc):
            Zq = embed_whitened(st, Xr)
            Zqc = embed_whitened(st_cz, Xc)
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

        m_b = score_pool(huber_rg, huber_cz)
        attn_rg = pool_attn(attn, [member_feats(rg, it) for it in val], device)
        mean_cz = np.stack([np.mean(member_feats(cz, it), 0) for it in val]).astype(np.float32)
        m_a = score_pool(attn_rg, mean_cz)
        m_a2 = score_pool(attn_rg, huber_cz)
        best = max(
            [("attn_rg_mean_cz", m_a), ("attn_rg_huber_cz", m_a2)],
            key=lambda t: t[1],
        )
        row = {
            "mouse": mouse,
            "n_val": int(len(yt)),
            "huber_base": m_b,
            "attn_rg_mean_cz": m_a,
            "attn_rg_huber_cz": m_a2,
            "best_arm": best[0],
            "best_ocf": best[1],
            "delta": best[1] - m_b,
        }
        rows.append(row)
        log(
            f"  {mouse}/S2 base={m_b:.3f} attn={m_a:.3f}/{m_a2:.3f} "
            f"best={best[0]} Δ={row['delta']:+.3f}"
        )
        memo.save()

    promote = bool(all(r["delta"] >= 0.30 for r in rows))
    summary = {
        "exp": "b5_trial_attn_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "rows": rows,
        "promote_fold1": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== B5 trial-attn Fold-0 ===")
    for r in rows:
        print(f"{r['mouse']} base={r['huber_base']:.2f} best={r['best_ocf']:.2f} Δ={r['delta']:+.3f}")
    print(f"promote_fold1={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
