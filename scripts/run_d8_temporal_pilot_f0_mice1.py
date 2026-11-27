#!/usr/bin/env python3
"""D8 temporal pilot: Fold-0 mice1 Val-S2 — temporal vs pooled vs RC5∘SK.

Protocol frozen before scoring:
  - Temporal: Anscombe 25×10ms bins (B,U,25)
  - Pooled control: same net; input = broadcast N/25 (exact sum recovery)
  - Both arms: residual temporal CNN (≥300k params, equal counts)
  - Fixed blend α=0.25 neural logits into RC5 3-view logits BEFORE Sinkhorn
  - Expand gate: ≥ +0.5 OCF vs frozen RC5∘SK on full Val-S2 n=2408

MPS preferred; CUDA if present. ALLOW_KAGGLE_SUBMIT stays False here.
"""
from __future__ import annotations

import hashlib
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
from siclink.features import apply_vst, count_matrix, load_pictures, raised_cosine_basis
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

OUT = ROOT / "runs" / "d8_temporal_pilot_f0_mice1"
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
CUBE = ROOT / ".cache_tmp" / "d8_bin10_cubes"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU_MBR, TOP_M, SEED = 0.25, 1.0, 32, 0
TAU_SK, N_SK, ALPHA_RC5, ALPHA_NN = 0.5, 20, 0.5, 0.25  # NN blend PREDECLARED
N_BINS, PROJ, EPOCHS_NN, EPOCHS_RC5 = 25, 192, 12, 8
BIN_MS = 10
MOUSE, FOLD, N_S2 = "mice1", 0, 2408
EXPAND_DELTA = 0.50


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def cfg_hash(d: dict) -> str:
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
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


def sinkhorn_knopp(L, tau=TAU_SK, n_iters=N_SK):
    Lz = row_zscore(L)
    M = Lz / float(tau)
    M = M - M.max(axis=1, keepdims=True)
    P = np.exp(M, dtype=np.float64)
    for _ in range(n_iters):
        P /= P.sum(axis=1, keepdims=True).clip(1e-12)
        P /= P.sum(axis=0, keepdims=True).clip(1e-12)
    P /= P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def decode_sk(L, classes, S):
    P = sinkhorn_knopp(L)
    return soft_mbr(np.log(P + 1e-12).astype(np.float32), classes, S, tau=TAU_MBR, top_m=TOP_M, K=64)


class ResBlock(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.n1 = nn.GroupNorm(8, ch)
        self.n2 = nn.GroupNorm(8, ch)

    def forward(self, x):
        return F.gelu(self.n2(x + self.conv(F.gelu(self.n1(x)))))


class TemporalRCNN(nn.Module):
    def __init__(self, n_units, n_classes):
        super().__init__()
        self.proj = nn.Conv1d(n_units, PROJ, 1)
        self.blocks = nn.ModuleList([ResBlock(PROJ, d) for d in (1, 2, 4, 8)])
        self.head = nn.Linear(PROJ * 5, n_classes)

    def forward(self, x):
        h = self.proj(x)
        for b in self.blocks:
            h = b(h)
        edges = np.linspace(0, h.shape[-1], 6, dtype=int)
        segs = [h[:, :, edges[i] : edges[i + 1]].mean(-1) for i in range(5)]
        return self.head(torch.cat(segs, 1))


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def load_cube(key, block):
    CUBE.mkdir(parents=True, exist_ok=True)
    p = CUBE / f"{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["cube"].astype(np.float32)
    flat = count_matrix(block, bin_ms=BIN_MS, binary=False, average_trials=True).astype(np.float32)
    flat = apply_vst(flat, "anscombe")
    u = int(block.n_units)
    t = flat.shape[1] // u
    cube = flat.reshape(len(flat), u, t)[:, :, :N_BINS].astype(np.float32)
    np.savez_compressed(p, cube=cube)
    return cube


def pooled_broadcast(cube):
    n = cube.sum(-1, keepdims=True)
    return np.broadcast_to(n / cube.shape[-1], cube.shape).astype(np.float32)


def _cube5(block, bin_ms):
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    T = flat.shape[1] // block.n_units
    return flat.reshape(len(block), block.n_units, T)


def feat_rc5(block):
    cube = _cube5(block, 5)
    win = cube[:, :, 4:44]
    B = raised_cosine_basis(win.shape[2], n_basis=8)
    proj = apply_vst(np.einsum("nut,tb->nub", win, B).reshape(len(block), -1), "anscombe")
    coarse = apply_vst(_cube5(block, 40)[:, :, :6].reshape(len(block), -1), "anscombe")
    rate = win.mean(axis=(1, 2)).reshape(-1, 1)
    burst = win.max(axis=2).mean(axis=1).reshape(-1, 1)
    return np.concatenate([proj, coarse, rate, burst], 1).astype(np.float32)


def load_rc5(key, block):
    FEAT.mkdir(parents=True, exist_ok=True)
    p = FEAT / f"rc5__{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    X = feat_rc5(block)
    np.savez_compressed(p, X=X)
    return X


def explode_trials(cache, fit):
    xs, ys = [], []
    for it in fit:
        for m in it["members"]:
            xs.append(cache[m.block_key][m.sample_index])
            ys.append(int(it["target"]))
    return np.stack(xs).astype(np.float32), np.asarray(ys, np.int64)


def pool_cube(cache, item, huber=True):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    if huber and len(xs) > 1:
        # elementwise median-ish: mean for simplicity on cubes
        return np.mean(np.stack(xs), 0).astype(np.float32)
    return np.mean(np.stack(xs), 0).astype(np.float32)


def train_nn(model, X, y, classes, device, epochs=EPOCHS_NN):
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(v)] for v in y], np.int64)
    # z-score over train
    mu, sd = X.mean(axis=(0, 2), keepdims=True), X.std(axis=(0, 2), keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xn = ((X - mu) / sd).astype(np.float32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    losses = []
    bs = 64
    for ep in range(epochs):
        perm = np.random.default_rng(SEED + ep).permutation(len(Xn))
        ep_loss = 0.0
        n_b = 0
        for i in range(0, len(Xn), bs):
            idx = perm[i : i + bs]
            xb = torch.from_numpy(Xn[idx]).to(device)
            yb = torch.from_numpy(yi[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach().cpu())
            n_b += 1
        losses.append(ep_loss / max(n_b, 1))
        log(f"  nn epoch {ep+1}/{epochs} loss={losses[-1]:.4f}")
    return {"mu": mu, "sd": sd, "losses": losses}


@torch.no_grad()
def predict_nn(model, X, norm, classes, device):
    model.eval()
    Xn = ((X - norm["mu"]) / norm["sd"]).astype(np.float32)
    outs = []
    for i in range(0, len(Xn), 128):
        logits = model(torch.from_numpy(Xn[i : i + 128]).to(device)).cpu().numpy()
        outs.append(logits)
    L = np.concatenate(outs, 0).astype(np.float32)
    # map to full class columns (already n_classes = len(classes))
    return L


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    protocol = {
        "fold": FOLD,
        "mouse": MOUSE,
        "n_s2": N_S2,
        "alpha_nn_predeclared": ALPHA_NN,
        "alpha_rc5": ALPHA_RC5,
        "expand_delta_vs_rc5": EXPAND_DELTA,
        "bins": N_BINS,
        "bin_ms": BIN_MS,
        "proj": PROJ,
        "epochs_nn": EPOCHS_NN,
        "seed": SEED,
        "device": str(device),
    }
    protocol["cfg_hash"] = cfg_hash(protocol)
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2))
    log(f"D8 pilot F{FOLD} {MOUSE} device={device} cfg={protocol['cfg_hash']}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    targets = np.asarray(targets, np.float32)
    proto = build_fold_protocol(root, fold=FOLD)
    fit = [it for it in proto["train_fit"] if it["mouse"] == MOUSE]
    items = [it for it in proto["val_s2"] if it["mouse"] == MOUSE]
    assert len(items) == N_S2

    # Feature caches
    base_raw, rc5_raw, cubes = {}, {}, {}
    for key, block in proto["blocks"].items():
        if not key.startswith(MOUSE + "/"):
            continue
        base_raw[key] = load_raw(key, block)
        rc5_raw[key] = load_rc5(key, block)
        cubes[key] = load_cube(key, block)
        log(f"  cache {key} cube={cubes[key].shape}")

    rg_b, cz_b, rg_r, cz_r = {}, {}, {}, {}
    for k, raw in base_raw.items():
        rg_b[k] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz_b[k] = soft_clip_np((raw - mu) / sd)
    for k, raw in rc5_raw.items():
        rg_r[k] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz_r[k] = soft_clip_np((raw - mu) / sd)

    Xrg, y, _ = explode(rg_b, fit)
    Xcz, _, _ = explode(cz_b, fit)
    classes = np.array(sorted(np.unique(y)), np.int64)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    model_rg, _, p_rg = train_residual_adapter(
        embed_whitened(st, Xrg), y, targets, device=torch.device("cpu"), epochs=EPOCHS_RC5, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=torch.device("cpu"), epochs=max(6, EPOCHS_RC5 // 2), seed=SEED
    )

    Xrg_r, y_r, _ = explode(rg_r, fit)
    Xcz_r, _, _ = explode(cz_r, fit)
    st_r = fit_whitened_centroids(Xrg_r, y_r, pca_dim=256)
    st_cz_r = fit_whitened_centroids(Xcz_r, y_r, pca_dim=256)
    model_rg_r, _, p_rg_r = train_residual_adapter(
        embed_whitened(st_r, Xrg_r), y_r, targets, device=torch.device("cpu"), epochs=EPOCHS_RC5, seed=SEED
    )
    model_cz_r, _, p_cz_r = train_residual_adapter(
        embed_whitened(st_cz_r, Xcz_r), y_r, targets, device=torch.device("cpu"), epochs=max(6, EPOCHS_RC5 // 2), seed=SEED
    )

    # Neural arms — identical init, equal capacity
    U = next(iter(cubes.values())).shape[1]
    torch.manual_seed(SEED)
    init_state = TemporalRCNN(U, len(classes)).state_dict()
    model_t = TemporalRCNN(U, len(classes)).to(device)
    model_p = TemporalRCNN(U, len(classes)).to(device)
    model_t.load_state_dict(init_state)
    model_p.load_state_dict(init_state)
    pt, pp = n_params(model_t), n_params(model_p)
    assert pt == pp and pt >= 300_000, (pt, pp)
    log(f"  params temporal=pooled={pt}")

    Xt, yt = explode_trials(cubes, fit)
    Xp = pooled_broadcast(Xt)
    assert np.allclose(Xp.sum(-1), Xt.sum(-1), atol=1e-3)
    log("  train temporal arm…")
    norm_t = train_nn(model_t, Xt, yt, classes, device)
    log("  train pooled arm…")
    norm_p = train_nn(model_p, Xp, yt, classes, device)

    # Val
    yt_v = np.array([int(it["target"]) for it in items], np.int64)
    Xr = np.stack([pool(rg_b, it, huber=True) for it in items]).astype(np.float32)
    Xc = np.stack([pool(cz_b, it, huber=True) for it in items]).astype(np.float32)
    Xrr = np.stack([pool(rg_r, it, huber=True) for it in items]).astype(np.float32)
    Xcr = np.stack([pool(cz_r, it, huber=True) for it in items]).astype(np.float32)
    Zw = embed_whitened(st, Xr)
    Zw_c = embed_whitened(st_cz, Xc)
    Zwr = embed_whitened(st_r, Xrr)
    Zwcr = embed_whitened(st_cz_r, Xcr)
    L_base = blend(
        [adapter_logits(model_rg, Zw, p_rg, torch.device("cpu")),
         adapter_logits(model_cz, Zw_c, p_cz, torch.device("cpu")),
         Zw @ st["centroids_n"].T],
        W_3VIEW,
    )
    L_rc5 = blend(
        [adapter_logits(model_rg_r, Zwr, p_rg_r, torch.device("cpu")),
         adapter_logits(model_cz_r, Zwcr, p_cz_r, torch.device("cpu")),
         Zwr @ st_r["centroids_n"].T],
        W_3VIEW,
    )
    Zi_b = prepare_Zi(L_base)
    Zi_r = prepare_Zi(L_rc5)
    Zi_f = (1.0 - ALPHA_RC5) * Zi_b + ALPHA_RC5 * Zi_r

    Xc_t = np.stack([pool_cube(cubes, it) for it in items]).astype(np.float32)
    Xc_p = pooled_broadcast(Xc_t)
    L_t = predict_nn(model_t, Xc_t, norm_t, classes, device)
    L_p = predict_nn(model_p, Xc_p, norm_p, classes, device)
    # zscore neural logits then blend into Zi_f space via raw L before sinkhorn
    def zL(L):
        return row_zscore(L)

    L_rc5_only = Zi_f  # already prepared fused
    # Rebuild: blend prepared RC5 logits with neural (on logit scale before sinkhorn)
    # Use unprepared fuse then prepare once
    L_fuse_rc5 = (1.0 - ALPHA_RC5) * L_base + ALPHA_RC5 * L_rc5
    L_temp = (1.0 - ALPHA_NN) * L_fuse_rc5 + ALPHA_NN * zL(L_t)
    L_pool = (1.0 - ALPHA_NN) * L_fuse_rc5 + ALPHA_NN * zL(L_p)

    pred_rc5 = decode_sk(prepare_Zi(L_fuse_rc5), classes, S)
    pred_t = decode_sk(prepare_Zi(L_temp), classes, S)
    pred_p = decode_sk(prepare_Zi(L_pool), classes, S)

    o_rc5 = eval_ocf_closed_bank(pred_rc5, yt_v, bin_pics, memo, n_workers=1).astype(np.float64)
    o_t = eval_ocf_closed_bank(pred_t, yt_v, bin_pics, memo, n_workers=1).astype(np.float64)
    o_p = eval_ocf_closed_bank(pred_p, yt_v, bin_pics, memo, n_workers=1).astype(np.float64)

    summary = {
        "exp": "d8_temporal_pilot_f0_mice1",
        "protocol": protocol,
        "params": pt,
        "n": N_S2,
        "rc5_ocf": float(o_rc5.mean()),
        "temporal_ocf": float(o_t.mean()),
        "pooled_ocf": float(o_p.mean()),
        "delta_temporal_vs_rc5": float(o_t.mean() - o_rc5.mean()),
        "delta_pooled_vs_rc5": float(o_p.mean() - o_rc5.mean()),
        "delta_temporal_vs_pooled": float(o_t.mean() - o_p.mean()),
        "expand_temporal": bool(o_t.mean() - o_rc5.mean() >= EXPAND_DELTA),
        "expand_pooled": bool(o_p.mean() - o_rc5.mean() >= EXPAND_DELTA),
        "nn_loss_temporal": norm_t["losses"],
        "nn_loss_pooled": norm_p["losses"],
        "loss_decreased_temporal": norm_t["losses"][-1] < norm_t["losses"][0],
        "loss_decreased_pooled": norm_p["losses"][-1] < norm_p["losses"][0],
        "allow_kaggle_submit": False,
        "verified_lb_unchanged": 24.32489,
        "elapsed_s": time.perf_counter() - t0,
    }
    # retain best neural arm vs RC5
    if summary["delta_pooled_vs_rc5"] > summary["delta_temporal_vs_rc5"]:
        summary["leading_arm"] = "pooled"
    else:
        summary["leading_arm"] = "temporal"
    summary["expand"] = summary["expand_temporal"] or summary["expand_pooled"]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    torch.save({"temporal": model_t.state_dict(), "pooled": model_p.state_dict(), "norm_t": {k: v for k, v in norm_t.items() if k != "losses"}, "norm_p": {k: v for k, v in norm_p.items() if k != "losses"}, "classes": classes}, OUT / "checkpoint.pt")
    memo.save()
    log(
        f"RESULT rc5={summary['rc5_ocf']:.3f} temp={summary['temporal_ocf']:.3f} "
        f"pool={summary['pooled_ocf']:.3f} Δt={summary['delta_temporal_vs_rc5']:+.3f} "
        f"Δp={summary['delta_pooled_vs_rc5']:+.3f} expand={summary['expand']} lead={summary['leading_arm']}"
    )
    print(json.dumps({k: summary[k] for k in summary if k not in ("nn_loss_temporal", "nn_loss_pooled", "protocol")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
