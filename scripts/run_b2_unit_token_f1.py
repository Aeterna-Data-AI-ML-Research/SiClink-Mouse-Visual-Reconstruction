#!/usr/bin/env python3
"""B2: Unit-token Transformer (SOPHON-minus-CCF) — Fold-1 Val-S2 feasibility.

Per-unit temporal tokens + learned unit ID embed + TransformerEncoder + attn pool.
Contrastive spike↔contour-PCA; fuse with 3-view Zi soft-MBR baseline.
Assert ≥300k trainable params. Full Val-S2 (no n≤400). CPU/MPS.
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
from siclink.features import apply_vst, count_matrix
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

OUT = ROOT / "runs" / "b2_unit_token_f1"
CUBE_CACHE = ROOT / ".cache_tmp" / "b2_unit_cubes"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
CONTRAST_EP, BS, LR, TEMP = 20, 32, 1e-3, 0.07
ALPHA_GRID = (0.25, 0.5, 1.0, 1.5)
BIN_MS = 10
D_MODEL, N_HEADS, N_LAYERS, FF, D_PROJ = 128, 4, 3, 512, 256
EXPECTED_S2 = 2408
MIN_PARAMS = 300_000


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


def load_unit_cube(key, block) -> np.ndarray:
    """(N, U, T) Anscombe + block z-score. Distinct cache from multiscale flat feats."""
    CUBE_CACHE.mkdir(parents=True, exist_ok=True)
    p = CUBE_CACHE / f"{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    flat = count_matrix(block, bin_ms=BIN_MS, binary=False, average_trials=True).astype(np.float32)
    flat = apply_vst(flat, "anscombe")
    u = int(block.n_units)
    assert flat.shape[1] % u == 0, (flat.shape, u)
    t = flat.shape[1] // u
    if len(flat) > 1:
        mu, sd = flat.mean(0), flat.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        flat = (flat - mu) / sd
    X = flat.reshape(len(flat), u, t).astype(np.float32)
    np.savez_compressed(p, X=X)
    return X


def explode_cubes(cubes: dict, items) -> tuple[np.ndarray, np.ndarray]:
    """One row per member sample (matches closed_set_cv.explode)."""
    xs, ys = [], []
    for it in items:
        for ref in it["members"]:
            xs.append(cubes[ref.block_key][ref.sample_index])
            ys.append(int(it["target"]))
    return np.stack(xs, 0).astype(np.float32), np.asarray(ys, np.int64)


def pool_cubes(cubes: dict, items) -> tuple[np.ndarray, np.ndarray]:
    """Mean-pool members per val item (matches pool without Huber on cubes)."""
    xs, ys = [], []
    for it in items:
        mats = [cubes[m.block_key][m.sample_index] for m in it["members"]]
        xs.append(np.mean(np.stack(mats, 0), axis=0))
        ys.append(int(it["target"]))
    return np.stack(xs, 0).astype(np.float32), np.asarray(ys, np.int64)


class UnitTokenEncoder(nn.Module):
    """SOPHON-style unit tokens without CCF: temporal MLP + unit embed + Transformer."""

    def __init__(self, n_units: int, n_bins: int, d_model=D_MODEL):
        super().__init__()
        self.n_units = n_units
        self.time_mlp = nn.Sequential(
            nn.Linear(n_bins, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.unit_embed = nn.Embedding(n_units, d_model)
        # dropout=0: MPS scaled_dot_product_attention rejects dropout>0
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=N_HEADS,
            dim_feedforward=FF,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.pool_q = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(d_model, N_HEADS, dropout=0.0, batch_first=True)
        self.out = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, D_PROJ),
            nn.GELU(),
            nn.Linear(D_PROJ, D_PROJ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, U, T)
        b, u, _ = x.shape
        tok = self.time_mlp(x) + self.unit_embed.weight[None, :u, :]
        h = self.enc(tok)
        q = self.pool_q.expand(b, -1, -1)
        pooled, _ = self.pool_attn(q, h, h)
        return F.normalize(self.out(pooled.squeeze(1)), dim=-1)


class GlyphProj(nn.Module):
    def __init__(self, din: int, dout: int = D_PROJ):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, dout), nn.GELU(), nn.Linear(dout, dout))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def train_b2(X: np.ndarray, y: np.ndarray, Gfeat: np.ndarray, device) -> tuple[UnitTokenEncoder, np.ndarray, list[float]]:
    torch.manual_seed(SEED)
    n_units, n_bins = X.shape[1], X.shape[2]
    enc = UnitTokenEncoder(n_units, n_bins).to(device)
    gp = GlyphProj(Gfeat.shape[1]).to(device)
    n_params = count_params(enc) + count_params(gp)
    assert n_params >= MIN_PARAMS, f"params={n_params} < {MIN_PARAMS} (no linear proxy)"
    log(f"  B2 params={n_params:,} (enc={count_params(enc):,} gp={count_params(gp):,}) U={n_units} T={n_bins}")
    opt = torch.optim.AdamW(list(enc.parameters()) + list(gp.parameters()), lr=LR, weight_decay=1e-2)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y)
    G = torch.from_numpy(Gfeat.astype(np.float32)).to(device)
    n = len(X)
    losses = []
    for ep in range(CONTRAST_EP):
        perm = torch.randperm(n)
        total, steps = 0.0, 0
        for i in range(0, n, BS):
            idx = perm[i : i + BS]
            if len(idx) < 8:
                continue
            zs = enc(Xt[idx].to(device))
            gg = gp(G[yt[idx]])
            loss = F.cross_entropy(zs @ gg.T / TEMP, torch.arange(len(idx), device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            steps += 1
        mean_l = total / max(steps, 1)
        losses.append(mean_l)
        if ep % 5 == 0 or ep == CONTRAST_EP - 1:
            log(f"    ep{ep} loss={mean_l:.4f}")
    assert losses[-1] < losses[0] - 0.05, f"loss not decreasing: {losses[0]:.4f}→{losses[-1]:.4f}"
    with torch.no_grad():
        Gemb = gp(G).cpu().numpy().astype(np.float32)
    return enc, Gemb, losses


@torch.no_grad()
def encode_batches(enc, X, device, bs=128):
    enc.eval()
    outs = []
    for i in range(0, len(X), bs):
        outs.append(enc(torch.from_numpy(X[i : i + bs]).to(device)).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"B2 unit-token Fold-1 device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    from siclink.features import load_pictures

    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    Gfeat = np.asarray(Gfeat, dtype=np.float32)
    proto = build_fold_protocol(root, fold=1)

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} ===")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        val = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        assert len(val) == EXPECTED_S2, (mouse, len(val), EXPECTED_S2)

        # baseline multiscale path
        rg, cz, cubes = {}, {}, {}
        for key, block in proto["blocks"].items():
            if not key.startswith(mouse + "/"):
                continue
            raw = load_raw(key, block)
            rg[key] = rank_gauss_block(raw)
            mu, sd = raw.mean(0), raw.std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            cz[key] = soft_clip_np((raw - mu) / sd)
            cubes[key] = load_unit_cube(key, block)
            log(f"  cache {key} cube={cubes[key].shape}")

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

        Xtr, ytr = explode_cubes(cubes, fit)
        assert len(Xtr) == len(ytr) == len(y)
        enc, Gemb, losses = train_b2(Xtr, ytr, Gfeat, device)
        Gn = Gemb[classes] / (np.linalg.norm(Gemb[classes], axis=1, keepdims=True) + 1e-8)

        Xv, yt = pool_cubes(cubes, val)
        assert len(Xv) == EXPECTED_S2
        Xr = np.stack([pool(rg, it, huber=True) for it in val]).astype(np.float32)
        Xc = np.stack([pool(cz, it, huber=True) for it in val]).astype(np.float32)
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
        pred_b = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
        m_b = float(eval_ocf_closed_bank(pred_b, yt, bin_pics, memo, n_workers=1).mean())

        Zp = encode_batches(enc, Xv, device)
        L_u = Zp @ Gn.T
        pred_u = soft_mbr(row_zscore(L_u), classes, S, tau=TAU, top_m=TOP_M, K=64)
        m_u = float(eval_ocf_closed_bank(pred_u, yt, bin_pics, memo, n_workers=1).mean())

        best = {"arm": "unit_only", "ocf": m_u, "delta": m_u - m_b}
        for a in ALPHA_GRID:
            Zi_f = row_zscore(Zi) + float(a) * row_zscore(L_u)
            pred = soft_mbr(Zi_f, classes, S, tau=TAU, top_m=TOP_M, K=64)
            m = float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())
            d = m - m_b
            if d > best["delta"]:
                best = {"arm": f"fuse_a{a}", "ocf": m, "delta": d}

        row = {
            "mouse": mouse,
            "n_val": int(len(yt)),
            "base": m_b,
            "unit_only": m_u,
            "best_arm": best["arm"],
            "best_ocf": best["ocf"],
            "delta": best["delta"],
            "loss0": losses[0],
            "loss_last": losses[-1],
            "n_params_asserted": True,
        }
        rows.append(row)
        log(
            f"  {mouse}/S2 n={len(yt)} base={m_b:.3f} unit={m_u:.3f} "
            f"best={best['arm']} OCF={best['ocf']:.3f} Δ={best['delta']:+.3f}"
        )
        memo.save()

    promote = bool(all(r["delta"] >= 0.30 for r in rows))
    summary = {
        "exp": "b2_unit_token_f1",
        "fold": 1,
        "task": "S2",
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "min_params": MIN_PARAMS,
        "rows": rows,
        "promote_fold1": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== B2 unit-token Fold-1 Val-S2 ===")
    for r in rows:
        print(
            f"{r['mouse']} base={r['base']:.2f} unit={r['unit_only']:.2f} "
            f"{r['best_arm']}={r['best_ocf']:.2f} Δ={r['delta']:+.3f}"
        )
    print(f"promote_fold1={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
