#!/usr/bin/env python3
"""D8 full validation: pooled-input RCNN add-on vs RC5∘SK — 2 folds × both mice.

Resume-safe: writes progress JSON + per-slot checkpoints under OUT/.
Leading arm from pilot = pooled (Δ+1.03 vs RC5 on F0 mice1).
ALLOW_KAGGLE_SUBMIT=False (research only).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(os.environ.get("SICLINK_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from siclink.autoresearch.closed_set_cv import blend, explode, load_raw, pool, soft_mbr
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import apply_vst, count_matrix, load_pictures, raised_cosine_basis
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

OUT = Path(os.environ.get("D8_OUT", str(ROOT / "runs" / "d8_pooled_2fold")))
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
CUBE = ROOT / ".cache_tmp" / "d8_bin10_cubes"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU_MBR, TOP_M, SEED = 0.25, 1.0, 32, 0
TAU_SK, N_SK, ALPHA_RC5, ALPHA_NN = 0.5, 20, 0.5, 0.25
N_BINS, PROJ, EPOCHS_NN, EPOCHS_RC5 = 25, 192, 12, 8
N_S2 = 2408
PROGRESS = OUT / "progress.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def save_progress(d: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / "progress.json.tmp"
    tmp.write_text(json.dumps(d, indent=2, default=float))
    tmp.replace(PROGRESS)


def load_progress() -> dict:
    if PROGRESS.exists():
        return json.loads(PROGRESS.read_text())
    return {"slots": {}, "started_at": time.time()}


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


def load_cube(key, block):
    CUBE.mkdir(parents=True, exist_ok=True)
    p = CUBE / f"{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["cube"].astype(np.float32)
    flat = count_matrix(block, bin_ms=10, binary=False, average_trials=True).astype(np.float32)
    flat = apply_vst(flat, "anscombe")
    u = int(block.n_units)
    t = flat.shape[1] // u
    cube = flat.reshape(len(flat), u, t)[:, :, :N_BINS].astype(np.float32)
    np.savez_compressed(p, cube=cube)
    return cube


def pooled_broadcast(cube):
    n = cube.sum(-1, keepdims=True)
    return np.broadcast_to(n / cube.shape[-1], cube.shape).copy().astype(np.float32)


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


def pool_cube(cache, item):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    return np.mean(np.stack(xs), 0).astype(np.float32)


def train_nn(model, X, y, classes, device, ckpt_path: Path, epochs=EPOCHS_NN):
    if ckpt_path.exists():
        blob = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(blob["state"])
        log(f"  resumed NN from {ckpt_path.name}")
        return blob["norm"], blob.get("losses", [])
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(v)] for v in y], np.int64)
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
        # epoch checkpoint
        torch.save(
            {"state": model.state_dict(), "norm": {"mu": mu, "sd": sd}, "losses": losses, "epoch": ep + 1},
            ckpt_path.with_suffix(f".ep{ep+1}.pt"),
        )
        log(f"  nn epoch {ep+1}/{epochs} loss={losses[-1]:.4f}")
    norm = {"mu": mu, "sd": sd}
    torch.save({"state": model.state_dict(), "norm": norm, "losses": losses}, ckpt_path)
    return norm, losses


@torch.no_grad()
def predict_nn(model, X, norm, device):
    model.eval()
    Xn = ((X - norm["mu"]) / norm["sd"]).astype(np.float32)
    outs = []
    for i in range(0, len(Xn), 128):
        outs.append(model(torch.from_numpy(Xn[i : i + 128]).to(device)).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def run_slot(fold, mouse, device, bin_pics, S, memo, targets, progress):
    key = f"f{fold}_{mouse}"
    if key in progress.get("slots", {}) and progress["slots"][key].get("done"):
        log(f"SKIP {key} (already done)")
        return progress["slots"][key]

    slot_dir = OUT / "slots" / key
    slot_dir.mkdir(parents=True, exist_ok=True)
    log(f"=== {key} ===")
    proto = build_fold_protocol(resolve_official_root(cache_tmp=True, repo=ROOT), fold=fold)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
    assert len(items) == N_S2

    base_raw, rc5_raw, cubes = {}, {}, {}
    for bk, block in proto["blocks"].items():
        if not bk.startswith(mouse + "/"):
            continue
        base_raw[bk] = load_raw(bk, block)
        rc5_raw[bk] = load_rc5(bk, block)
        cubes[bk] = load_cube(bk, block)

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

    U = next(iter(cubes.values())).shape[1]
    torch.manual_seed(SEED + fold * 17)
    model = TemporalRCNN(U, len(classes)).to(device)
    Xt, yt = explode_trials(cubes, fit)
    Xp = pooled_broadcast(Xt)
    norm, losses = train_nn(model, Xp, yt, classes, device, slot_dir / "pooled_nn.pt")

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
    L_rc5v = blend(
        [adapter_logits(model_rg_r, Zwr, p_rg_r, torch.device("cpu")),
         adapter_logits(model_cz_r, Zwcr, p_cz_r, torch.device("cpu")),
         Zwr @ st_r["centroids_n"].T],
        W_3VIEW,
    )
    L_fuse = (1.0 - ALPHA_RC5) * L_base + ALPHA_RC5 * L_rc5v
    Xc_p = pooled_broadcast(np.stack([pool_cube(cubes, it) for it in items]).astype(np.float32))
    L_nn = predict_nn(model, Xc_p, norm, device)
    L_pool = (1.0 - ALPHA_NN) * L_fuse + ALPHA_NN * row_zscore(L_nn)

    pred_rc5 = decode_sk(prepare_Zi(L_fuse), classes, S)
    pred_p = decode_sk(prepare_Zi(L_pool), classes, S)
    o_rc5 = eval_ocf_closed_bank(pred_rc5, yt_v, bin_pics, memo, n_workers=1).astype(np.float64)
    o_p = eval_ocf_closed_bank(pred_p, yt_v, bin_pics, memo, n_workers=1).astype(np.float64)
    zinfo = paired_sample_bootstrap_z(o_p, o_rc5, n_boot=500, seed=SEED + fold)
    np.savez_compressed(slot_dir / "ocf_vecs.npz", rc5=o_rc5, pooled=o_p, yt=yt_v)
    row = {
        "fold": fold,
        "mouse": mouse,
        "n": N_S2,
        "rc5_ocf": float(o_rc5.mean()),
        "pooled_ocf": float(o_p.mean()),
        "delta": float(o_p.mean() - o_rc5.mean()),
        "z": float(zinfo["z"]),
        "ci95": zinfo["ci95"],
        "nn_loss_end": losses[-1] if losses else None,
        "params": sum(p.numel() for p in model.parameters()),
        "done": True,
    }
    log(f"  {key} rc5={row['rc5_ocf']:.3f} pool={row['pooled_ocf']:.3f} Δ={row['delta']:+.3f} z={row['z']:.2f}")
    memo.save()
    return row


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    progress = load_progress()
    progress["device"] = str(device)
    save_progress(progress)
    log(f"D8 pooled 2-fold resumeable device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo_path = ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz"
    if not memo_path.exists():
        alt = ROOT / ".cache_tmp" / "exp06_overnight" / "exact_pair_ocf_memo.npz"
        if alt.exists():
            memo_path = alt
    memo = ExactPairOCFMemo(memo_path)
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    targets = np.asarray(targets, np.float32)

    rows = []
    for fold in (0, 1):
        for mouse in ("mice1", "mice2"):
            row = run_slot(fold, mouse, device, bin_pics, S, memo, targets, progress)
            progress.setdefault("slots", {})[f"f{fold}_{mouse}"] = row
            save_progress(progress)
            rows.append(row)

    delta = float(np.mean([r["delta"] for r in rows]))
    per_fold = {f: float(np.mean([r["delta"] for r in rows if r["fold"] == f])) for f in (0, 1)}
    mouse_d = {m: float(np.mean([r["delta"] for r in rows if r["mouse"] == m])) for m in ("mice1", "mice2")}
    # pooled z from concatenated
    ocf_p = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "ocf_vecs.npz")["pooled"] for r in rows])
    ocf_r = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "ocf_vecs.npz")["rc5"] for r in rows])
    z_pool = paired_sample_bootstrap_z(ocf_p, ocf_r, n_boot=500, seed=1)
    gates = {
        "delta_T2_ge_0.30": delta >= 0.30,
        "em_ge_0.10": (delta / 3) >= 0.10,
        "z_ge_2.5": z_pool["z"] >= 2.5,
        "per_fold_positive": all(v > 0 for v in per_fold.values()),
        "no_mouse_regression": all(v >= 0 for v in mouse_d.values()),
    }
    summary = {
        "exp": "d8_pooled_2fold",
        "arm": "pooled",
        "pilot_lead": "pooled",
        "rows": rows,
        "delta_T2": delta,
        "em_delta_proj": delta / 3.0,
        "per_fold_delta": per_fold,
        "mouse_delta": mouse_d,
        "pooled_z": z_pool["z"],
        "gates": gates,
        "promote": all(gates.values()),
        "allow_kaggle_submit": False,
        "verified_lb_unchanged": 24.32489,
        "elapsed_s": time.perf_counter() - t0,
        "device": str(device),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    progress["summary"] = summary
    progress["complete"] = True
    save_progress(progress)
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
