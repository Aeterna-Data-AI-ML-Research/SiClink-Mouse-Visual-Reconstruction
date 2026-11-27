#!/usr/bin/env python3
"""Exp21 (Codex #5): Task3 repeat-contrastive on rank-Gauss branch vs Exp03-style incumbent.

Pilot: Fold-0 mice1 Val-S3 n=7224. Need Δ≥+0.50 vs incumbent + beat CE-only + R@20↑.
Then confirm 2-fold both mice with ΔT3≥0.30, z≥2.5, no cell regress.
ALLOW_KAGGLE_SUBMIT=False. MPS train. No submit.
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
from siclink.exp03_model import ResidualAdapter, adapter_logits, soft_clip_np, train_residual_adapter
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

OUT = ROOT / "runs" / "exp21_t3_repeat_contrastive"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, SEED = 0.25, 0.75, 16, 21
EPOCHS, BS_G, LR, TEMP, LAM_CON = 20, 128, 1e-3, 0.10, 0.25
N_S3, N_S2, N_S1 = 7224, 2408, 340
MIN_PARAMS = 300_000
PILOT_DELTA = 0.50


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


class ContrastiveRG(nn.Module):
    """Whitened input → residual MLP → L2 emb(256) + class logits via emb·W."""

    def __init__(self, d_in: int, n_classes: int, emb=256, hidden=512):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, emb)
        self.cls = nn.Linear(emb, n_classes, bias=False)

    def forward(self, x):
        h = F.gelu(self.fc1(x))
        h = h + F.gelu(self.fc2(h))
        z = F.normalize(self.fc3(h), dim=-1)
        logits = self.cls(z)
        return logits, z


def recall_at_k(logits, y_idx, k=20):
    top = np.argpartition(-logits, kth=min(k, logits.shape[1] - 1), axis=1)[:, :k]
    hit = np.array([int(y_idx[i]) in set(top[i].tolist()) for i in range(len(y_idx))], np.float64)
    return float(hit.mean())


def build_pair_batches(fit_items, cache, classes, rng):
    """For each glyph with ≥2 trials, sample pairs (prefer cross-session)."""
    c2i = {int(c): i for i, c in enumerate(classes)}
    by_g = {}
    for it in fit_items:
        g = int(it["target"])
        if g not in c2i:
            continue
        for m in it["members"]:
            by_g.setdefault(g, []).append((m.block_key, m.sample_index, m.block_key.split("/")[1] if "/" in m.block_key else ""))
    glyphs = [g for g, ms in by_g.items() if len(ms) >= 2]
    return by_g, glyphs, c2i


def train_contrastive(model, Zw_trials, y_trials, sess_trials, by_g, glyphs, c2i, device, lam_con, tag):
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params >= MIN_PARAMS, n_params
    # index map trial rows: we'll use exploded arrays with session labels
    # Rebuild exploded with session
    losses = []
    model.train()
    rng = np.random.default_rng(SEED)
    # pre-stack features per glyph
    feat_by_g = {}
    for g in glyphs:
        xs, ss = [], []
        for bk, si, sess in by_g[g]:
            # find matching row in Zw_trials — use direct cache lookup via stored arrays
            pass
    # Simpler: use exploded Zw_trials/y_trials; sample glyph batches from unique y
    Xt = torch.from_numpy(Zw_trials.astype(np.float32))
    yt = torch.from_numpy(y_trials.astype(np.int64))
    # group indices
    idx_by_class = {}
    for i, yi in enumerate(y_trials):
        idx_by_class.setdefault(int(yi), []).append(i)
    usable = [c for c, ix in idx_by_class.items() if len(ix) >= 2]
    for ep in range(EPOCHS):
        rng.shuffle(usable)
        ep_loss = 0.0
        n_b = 0
        for start in range(0, len(usable), BS_G):
            batch_g = usable[start : start + BS_G]
            if len(batch_g) < 8:
                continue
            i1, i2, yi = [], [], []
            for g in batch_g:
                ix = idx_by_class[g]
                a, b = rng.choice(ix, size=2, replace=False)
                i1.append(a)
                i2.append(b)
                yi.append(c2i[g])
            x1 = Xt[i1].to(device)
            x2 = Xt[i2].to(device)
            yb = torch.tensor(yi, dtype=torch.long, device=device)
            logits1, z1 = model(x1)
            logits2, z2 = model(x2)
            ce = 0.5 * (F.cross_entropy(logits1, yb) + F.cross_entropy(logits2, yb))
            if lam_con > 0:
                # supervised contrastive on 2B embeddings with labels yb repeated
                z = torch.cat([z1, z2], 0)
                y = torch.cat([yb, yb], 0)
                sim = (z @ z.T) / TEMP
                mask = torch.eq(y[:, None], y[None, :]).float()
                logits_mask = torch.ones_like(mask) - torch.eye(len(y), device=device)
                mask = mask * logits_mask
                # for numerical stability
                sim = sim - sim.max(dim=1, keepdim=True).values.detach()
                exp_sim = torch.exp(sim) * logits_mask
                log_prob = sim - torch.log(exp_sim.sum(1, keepdim=True).clip(1e-12))
                mean_log = (mask * log_prob).sum(1) / mask.sum(1).clip(1e-12)
                con = -mean_log.mean()
                loss = ce + lam_con * con
            else:
                loss = ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach().cpu())
            n_b += 1
        losses.append(ep_loss / max(n_b, 1))
        log(f"  {tag} ep{ep+1}/{EPOCHS} loss={losses[-1]:.4f} params={n_params} lam={lam_con}")
    return losses, n_params


@torch.no_grad()
def predict_logits(model, X, device):
    model.eval()
    outs = []
    Xt = torch.from_numpy(X.astype(np.float32))
    for i in range(0, len(X), 256):
        logits, _ = model(Xt[i : i + 256].to(device))
        outs.append(logits.cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def run_pilot():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"Exp21 T3 repeat-contrastive pilot F0 mice1 device={device}")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "exp": "exp21_t3_repeat_contrastive",
                "pilot": "f0_mice1",
                "lam_con": LAM_CON,
                "temp": TEMP,
                "epochs": EPOCHS,
                "seed": SEED,
                "allow_kaggle_submit": False,
            },
            indent=2,
        )
    )

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo_path = ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz"
    memo = ExactPairOCFMemo(memo_path if memo_path.exists() else CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    targets = np.asarray(targets, np.float32)

    fold, mouse = 0, "mice1"
    proto = build_fold_protocol(root, fold=fold)
    assert (
        sum(1 for it in proto["val_s1"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s2"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s3"] if it["mouse"] == mouse),
    ) == (N_S1, N_S2, N_S3)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    items = [it for it in proto["val_s3"] if it["mouse"] == mouse]
    assert len(items) == N_S3
    yt = np.array([int(it["target"]) for it in items], np.int64)

    raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    rg = {k: rank_gauss_block(v) for k, v in raw.items()}
    cz = {}
    for k, v in raw.items():
        mu, sd = v.mean(0), v.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[k] = soft_clip_np((v - mu) / sd)

    Xrg, y, _ = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    # incumbent: standard residual adapters on RG+CZ + LDA
    model_rg, classes, p_rg = train_residual_adapter(
        embed_whitened(st, Xrg), y, targets, device=torch.device("cpu"), epochs=8, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=torch.device("cpu"), epochs=6, seed=SEED
    )
    c2i = {int(c): i for i, c in enumerate(classes)}
    y_idx = np.array([c2i[int(t)] for t in y], np.int64)  # for training labels in CE models
    # val features
    Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
    Xc = np.stack([pool(cz, it, huber=True) for it in items]).astype(np.float32)
    Zw = embed_whitened(st, Xr)
    Zwc = embed_whitened(st_cz, Xc)
    L_rg = adapter_logits(model_rg, Zw, p_rg, torch.device("cpu"))
    L_cz = adapter_logits(model_cz, Zwc, p_cz, torch.device("cpu"))
    L_lda = Zw @ st["centroids_n"].T
    L_inc = blend([L_rg, L_cz, L_lda], W_3VIEW)
    pred_inc = soft_mbr(prepare_Zi(L_inc), classes, S, tau=TAU, top_m=TOP_M, K=64)
    o_inc = eval_ocf_closed_bank(pred_inc, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    r20_inc = recall_at_k(L_inc, np.array([c2i[int(t)] for t in yt]), 20)
    log(f"incumbent OCF={o_inc.mean():.3f} R@20={r20_inc:.3f}")

    # freeze CZ+LDA; replace RG branch with contrastive / CE-only
    Zw_fit = embed_whitened(st, Xrg).astype(np.float32)
    y_fit_idx = np.array([c2i[int(t)] for t in y], np.int64)
    by_g, glyphs, _ = build_pair_batches(fit, rg, classes, np.random.default_rng(SEED))

    def eval_arm(lam, tag):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        model = ContrastiveRG(Zw_fit.shape[1], len(classes)).to(device)
        losses, n_params = train_contrastive(
            model, Zw_fit, y, None, by_g, glyphs, c2i, device, lam, tag
        )
        L_nn = predict_logits(model, Zw, device)
        L = blend([L_nn, L_cz, L_lda], W_3VIEW)
        pred = soft_mbr(prepare_Zi(L), classes, S, tau=TAU, top_m=TOP_M, K=64)
        o = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).astype(np.float64)
        r20 = recall_at_k(L, np.array([c2i[int(t)] for t in yt]), 20)
        slot = OUT / "slots" / f"f{fold}_{mouse}_{tag}"
        slot.mkdir(parents=True, exist_ok=True)
        torch.save({"state": model.state_dict(), "losses": losses}, slot / "model.pt")
        np.savez_compressed(slot / "scores.npz", o=o, pred=pred, L=L)
        return {
            "ocf": float(o.mean()),
            "r20": r20,
            "delta_vs_inc": float(o.mean() - o_inc.mean()),
            "params": n_params,
            "loss_end": losses[-1],
            "loss_start": losses[0],
            "o": o,
        }

    cand = eval_arm(LAM_CON, "contrastive")
    ctrl = eval_arm(0.0, "ce_only")
    pilot_pass = (
        cand["delta_vs_inc"] >= PILOT_DELTA
        and cand["ocf"] > ctrl["ocf"]
        and cand["r20"] > r20_inc
        and cand["r20"] > ctrl["r20"]
    )
    summary = {
        "exp": "exp21_t3_repeat_contrastive",
        "phase": "pilot_f0_mice1",
        "incumbent_ocf": float(o_inc.mean()),
        "incumbent_r20": r20_inc,
        "cand": {k: cand[k] for k in cand if k != "o"},
        "ctrl": {k: ctrl[k] for k in ctrl if k != "o"},
        "pilot_pass": bool(pilot_pass),
        "verdict": "CONTINUE_CONFIRM" if pilot_pass else "KILL",
        "allow_kaggle_submit": False,
        "elapsed_s": time.perf_counter() - t0,
        "device": str(device),
    }
    np.savez_compressed(OUT / "pilot_f0_mice1.npz", o_inc=o_inc, o_cand=cand["o"], o_ctrl=ctrl["o"], yt=yt)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    return 0


def main():
    return run_pilot()


if __name__ == "__main__":
    raise SystemExit(main())
