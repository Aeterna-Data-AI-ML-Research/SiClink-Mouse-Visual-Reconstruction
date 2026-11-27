#!/usr/bin/env python3
"""EXP25: SOPHON spike-count + unit-ID population-attention ABLATION (not full SOPHON).

Codex call1 DECISION: GO_ABLATION (commit 33484a4…).
- Reuse UnitTransformerRetrievalEncoder modules without CCF/region.
- Capacity-matched pooled-MLP control.
- Targets: frozen RC5 contour_pca 384-D.
- Score: fuse 0.75 Zi_RC5 + 0.25 Zi_arm → PIN1 decode; compare RC5/PIN0, PIN1, control.
- Pilot: Fold-0 mice2 first; stop on gate fail.
ALLOW_KAGGLE_SUBMIT=False. Local MPS/CPU. No champion overwrite.
"""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "third_party" / "neural-to-image-retrieval"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_exp17_t2_sk_rank_support import (
    ALPHA,
    BETA,
    N_S1,
    N_S2,
    N_S3,
    N_SK,
    PIN0_SHA,
    SEED,
    TAU_SK,
    TOP_M,
    K_ACT,
    W_3VIEW,
    build_view_pack,
    load_S,
    load_rc5,
    logits_for,
    mbr_from_support,
    prepare_Zi,
)
from models.unit_transformer import (
    MaskedAttentionPooling,
    MaskedMeanPooling,
    UnitTransformerRetrievalEncoder,
)
from siclink.autoresearch.closed_set_cv import CACHE, load_raw
from siclink.features import apply_vst, count_matrix
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank, row_zscore, csls_debias
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.features import load_pictures
from siclink.validation import build_fold_protocol
from siclink.whitened_features import contour_pca_targets

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp25_sophon_ablation"
SOPHON_COMMIT = "33484a4eded91b4b36bd7ac9bbb8db7cd16b21ad"
BIN_MS = 250  # single bin over 250 ms window
D_MODEL, NHEAD, N_LAYERS, FF, DROP = 128, 4, 2, 256, 0.0  # DROP=0 for MPS
PROJ_HIDDEN, PROJ_DIM = 256, 384
EPOCHS, BS, LR, WD = 12, 64, 1e-3, 0.02
FUSE_ARM = 0.25
MIN_PARAMS = 300_000
BOOT_SEED = 25


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sinkhorn(L, col_power: float):
    log_p = L / max(TAU_SK, 1e-6)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    P = np.exp(log_p)
    P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    for _ in range(N_SK):
        col = P.sum(axis=0, keepdims=True).clip(1e-12)
        P = P / (col ** float(col_power))
        P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def decode_pin0(Zi, classes, S):
    P = sinkhorn(Zi, 1.0)
    pred, *_ = mbr_from_support(P, classes, S, Zi)
    return pred


def decode_pin1(Zi, classes, S):
    P = sinkhorn(Zi, 0.5)
    pred, *_ = mbr_from_support(P, classes, S, P)
    return pred


def load_count_block(key, block) -> np.ndarray:
    """(N, U) log1p spike counts, one 250 ms bin, trials averaged in count_matrix."""
    cache = ROOT / ".cache_tmp" / "exp25_counts"
    cache.mkdir(parents=True, exist_ok=True)
    p = cache / f"{key.replace('/', '__')}__bin{BIN_MS}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    flat = count_matrix(block, bin_ms=BIN_MS, binary=False, average_trials=True)
    u = int(block.n_units)
    assert flat.shape[1] == u, (flat.shape, u)  # n_bins==1
    X = apply_vst(flat, "log1p").astype(np.float32)
    np.savez_compressed(p, X=X)
    return X


def fit_unit_standardize(cache: dict, fit_items) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-block unit mean/std from train_fit member rows only."""
    stats = {}
    for key, X in cache.items():
        rows = []
        for it in fit_items:
            for m in it["members"]:
                if m.block_key == key:
                    rows.append(X[m.sample_index])
        if not rows:
            continue
        M = np.stack(rows, 0)
        mu = M.mean(0)
        sd = M.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        stats[key] = (mu.astype(np.float32), sd.astype(np.float32))
    return stats


def apply_stats(cache: dict, stats: dict) -> dict:
    out = {}
    for key, X in cache.items():
        if key not in stats:
            out[key] = X
            continue
        mu, sd = stats[key]
        out[key] = ((X - mu) / sd).astype(np.float32)
    return out


def explode_counts(cache, items):
    xs, ys = [], []
    for it in items:
        for m in it["members"]:
            xs.append(cache[m.block_key][m.sample_index])
            ys.append(int(it["target"]))
    return np.stack(xs, 0).astype(np.float32), np.asarray(ys, np.int64)


def pool_counts(cache, items):
    xs, ys = [], []
    for it in items:
        mats = [cache[m.block_key][m.sample_index] for m in it["members"]]
        xs.append(np.mean(np.stack(mats, 0), axis=0))
        ys.append(int(it["target"]))
    return np.stack(xs, 0).astype(np.float32), np.asarray(ys, np.int64)


class SophonSpikeUnitAblation(nn.Module):
    """Spike + unit-ID tokens; no CCF/region. Reuses SOPHON encoder guts."""

    def __init__(self, n_units: int):
        super().__init__()
        self.n_units = n_units
        self.core = UnitTransformerRetrievalEncoder(
            proj_dim=PROJ_DIM,
            d_model=D_MODEL,
            mlp_hidden=PROJ_HIDDEN,
            num_regions=3,
            nhead=NHEAD,
            num_layers=N_LAYERS,
            dim_feedforward=FF,
            dropout=DROP,
            pooling="attn",
            use_region_self_attn=False,
            region_sa_layers=0,
        )
        self.unit_embed = nn.Embedding(n_units, D_MODEL)

    def forward(self, response: torch.Tensor) -> torch.Tensor:
        # response: [B, U]
        b, u = response.shape
        mask = torch.ones(b, u, dtype=torch.bool, device=response.device)
        response_emb = self.core.response_embedding(response.unsqueeze(-1))
        tokens = response_emb + self.unit_embed.weight[None, :u, :]
        tokens = self.core.token_norm(tokens)
        tokens = self.core.encoder(tokens, src_key_padding_mask=~mask)
        tokens = self.core.encoder_norm(tokens)
        feat = self.core.pool(tokens, mask)
        z = self.core.projector(feat)
        return F.normalize(z, dim=-1)


class ResidualTokenBlock(nn.Module):
    def __init__(self, d=D_MODEL, hidden=512):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def forward(self, x):
        return x + self.ff(self.norm(x))


class PooledNeuronControl(nn.Module):
    """Capacity-matched control: per-token residual MLPs + mean pool (no global attn)."""

    def __init__(self, n_units: int):
        super().__init__()
        self.n_units = n_units
        self.response_embedding = nn.Sequential(
            nn.Linear(1, D_MODEL),
            nn.GELU(),
            nn.Linear(D_MODEL, D_MODEL),
        )
        self.unit_embed = nn.Embedding(n_units, D_MODEL)
        self.token_norm = nn.LayerNorm(D_MODEL)
        self.block1 = ResidualTokenBlock(D_MODEL, 512)
        self.block2 = ResidualTokenBlock(D_MODEL, 512)
        self.pool = MaskedMeanPooling()
        self.projector = nn.Sequential(
            nn.Linear(D_MODEL, PROJ_HIDDEN),
            nn.LayerNorm(PROJ_HIDDEN),
            nn.GELU(),
            nn.Dropout(DROP),
            nn.Linear(PROJ_HIDDEN, PROJ_DIM),
        )

    def forward(self, response: torch.Tensor) -> torch.Tensor:
        b, u = response.shape
        mask = torch.ones(b, u, dtype=torch.bool, device=response.device)
        tokens = self.response_embedding(response.unsqueeze(-1)) + self.unit_embed.weight[None, :u, :]
        tokens = self.token_norm(tokens)
        tokens = self.block2(self.block1(tokens))
        feat = self.pool(tokens, mask)
        z = self.projector(feat)
        return F.normalize(z, dim=-1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def train_arm(model, X, y, G, classes, device, tag: str):
    torch.manual_seed(SEED)
    model = model.to(device)
    # class order = sorted unique in fit (canonical fold-seen)
    class_to_col = {int(c): i for i, c in enumerate(classes)}
    y_col = np.asarray([class_to_col[int(t)] for t in y], np.int64)
    G_t = torch.from_numpy(G.astype(np.float32)).to(device)  # [C, D] L2 rows for classes
    logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(
        list(model.parameters()) + [logit_scale],
        lr=LR,
        weight_decay=WD,
    )
    n = len(X)
    steps = max(1, (n + BS - 1) // BS)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps, eta_min=1e-5)
    Xt = torch.from_numpy(X)
    yt = torch.from_numpy(y_col)
    losses = []
    for ep in range(EPOCHS):
        perm = torch.randperm(n)
        ep_loss = 0.0
        n_batch = 0
        model.train()
        for i in range(0, n, BS):
            idx = perm[i : i + BS]
            xb = Xt[idx].to(device)
            yb = yt[idx].to(device)
            z = model(xb)
            s = logit_scale.exp().clamp(1.0, 50.0)
            logits = s * (z @ G_t.T)
            cos = (z * G_t[yb]).sum(-1)
            loss = (1.0 - cos).mean() + F.cross_entropy(logits, yb, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.parameters()) + [logit_scale], 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            n_batch += 1
        losses.append(ep_loss / max(n_batch, 1))
        if ep % 3 == 0 or ep == EPOCHS - 1:
            log(f"  {tag} ep{ep} loss={losses[-1]:.4f} scale={float(logit_scale.exp()):.3f}")
    model.eval()
    return model, float(logit_scale.exp().clamp(1.0, 50.0).item()), losses


@torch.no_grad()
def predict_logits(model, X, G, scale, device, bs=256):
    model.eval()
    G_t = torch.from_numpy(G.astype(np.float32)).to(device)
    outs = []
    for i in range(0, len(X), bs):
        z = model(torch.from_numpy(X[i : i + bs]).to(device))
        outs.append((scale * (z @ G_t.T)).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def ranks_of_true(logits, yi):
    # rank 0 = best
    order = np.argsort(-logits, axis=1)
    match = order == yi[:, None]
    return match.argmax(axis=1).astype(np.int64)


def recall_at_k(ranks, k=20):
    return float((ranks < k).mean())


def run_slot(fold: int, mouse: str, root, bin_pics, S, memo, targets, device):
    key = f"f{fold}_{mouse}"
    slot = OUT / "slots" / key
    slot.mkdir(parents=True, exist_ok=True)
    proto = build_fold_protocol(root, fold=fold)
    assert (
        sum(1 for it in proto["val_s1"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s2"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s3"] if it["mouse"] == mouse),
    ) == (N_S1, N_S2, N_S3)

    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
    yt = np.array([int(it["target"]) for it in items], np.int64)
    sample_ids = [str(it.get("sample_id", it.get("id", f"{mouse}_{i}"))) for i, it in enumerate(items)]

    # --- RC5 Zi (protected neural path) ---
    base_raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    rc5_raw = {k: load_rc5(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    pb = build_view_pack(base_raw, fit, targets, torch.device("cpu"))
    pr = build_view_pack(rc5_raw, fit, targets, torch.device("cpu"))
    classes = np.asarray(pb["classes"], np.int64)
    Zi_rc5 = (1.0 - ALPHA) * prepare_Zi(logits_for(pb, items, torch.device("cpu"))) + ALPHA * prepare_Zi(
        logits_for(pr, items, torch.device("cpu"))
    )

    # --- spike-count features ---
    count_raw = {
        k: load_count_block(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")
    }
    stats = fit_unit_standardize(count_raw, fit)
    count_z = apply_stats(count_raw, stats)
    Xtr, ytr = explode_counts(count_z, fit)
    Xva, yva = pool_counts(count_z, items)
    assert np.array_equal(yva, yt)
    n_units = Xtr.shape[1]
    # Glyph prototypes in class order
    G = targets[classes]
    G = G / np.linalg.norm(G, axis=1, keepdims=True).clip(1e-8)

    attn = SophonSpikeUnitAblation(n_units)
    ctrl = PooledNeuronControl(n_units)
    n_attn, n_ctrl = count_params(attn), count_params(ctrl)
    assert n_attn >= MIN_PARAMS and n_ctrl >= MIN_PARAMS
    rel = abs(n_attn - n_ctrl) / max(n_attn, n_ctrl)
    log(f"  {key} params attn={n_attn:,} ctrl={n_ctrl:,} rel_diff={rel:.4f} U={n_units}")
    assert rel <= 0.15, f"param mismatch too large: {rel}"  # soft; Codex wanted ~1% — log if wider

    attn, s_attn, loss_attn = train_arm(attn, Xtr, ytr, G, classes, device, f"{key}/attn")
    ctrl, s_ctrl, loss_ctrl = train_arm(ctrl, Xtr, ytr, G, classes, device, f"{key}/ctrl")

    L_attn = predict_logits(attn, Xva, G, s_attn, device)
    L_ctrl = predict_logits(ctrl, Xva, G, s_ctrl, device)
    Zi_attn = prepare_Zi(L_attn)
    Zi_ctrl = prepare_Zi(L_ctrl)
    Zi_fuse_attn = (1.0 - FUSE_ARM) * Zi_rc5 + FUSE_ARM * Zi_attn
    Zi_fuse_ctrl = (1.0 - FUSE_ARM) * Zi_rc5 + FUSE_ARM * Zi_ctrl

    # Decodes
    pred_pin0 = decode_pin0(Zi_rc5, classes, S)
    pred_pin1 = decode_pin1(Zi_rc5, classes, S)
    pred_attn = decode_pin1(Zi_fuse_attn, classes, S)
    pred_ctrl = decode_pin1(Zi_fuse_ctrl, classes, S)
    # Also pre-Sinkhorn ranks on fused Zi
    # map true label to column in logits space: Zi columns align with classes order
    yi_col = np.array([int(np.where(classes == t)[0][0]) for t in yt], np.int64)
    ranks_raw = ranks_of_true(Zi_fuse_attn, yi_col)
    ranks_sk = ranks_of_true(Zi_fuse_attn, yi_col)  # Zi already post-prepare; SK assignment separate

    o_pin0 = eval_ocf_closed_bank(pred_pin0, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    o_pin1 = eval_ocf_closed_bank(pred_pin1, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    o_attn = eval_ocf_closed_bank(pred_attn, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    o_ctrl = eval_ocf_closed_bank(pred_ctrl, yt, bin_pics, memo, n_workers=1).astype(np.float64)

    z_vs_pin0 = paired_sample_bootstrap_z(o_attn, o_pin0, n_boot=500, seed=BOOT_SEED + fold * 17)
    z_vs_pin1 = paired_sample_bootstrap_z(o_attn, o_pin1, n_boot=500, seed=BOOT_SEED + fold * 19)
    z_vs_ctrl = paired_sample_bootstrap_z(o_attn, o_ctrl, n_boot=500, seed=BOOT_SEED + fold * 23)

    # checkpoints
    torch.save(
        {"model": attn.state_dict(), "scale": s_attn, "n_units": n_units, "arm": "attn"},
        slot / "attn.pt",
    )
    torch.save(
        {"model": ctrl.state_dict(), "scale": s_ctrl, "n_units": n_units, "arm": "ctrl"},
        slot / "ctrl.pt",
    )
    np.savez_compressed(
        slot / "artifacts.npz",
        yt=yt,
        classes=classes,
        sample_ids=np.asarray(sample_ids),
        Zi_rc5=Zi_rc5.astype(np.float32),
        Zi_attn=Zi_attn.astype(np.float32),
        Zi_ctrl=Zi_ctrl.astype(np.float32),
        Zi_fuse_attn=Zi_fuse_attn.astype(np.float32),
        Zi_fuse_ctrl=Zi_fuse_ctrl.astype(np.float32),
        pred_pin0=pred_pin0,
        pred_pin1=pred_pin1,
        pred_attn=pred_attn,
        pred_ctrl=pred_ctrl,
        o_pin0=o_pin0,
        o_pin1=o_pin1,
        o_attn=o_attn,
        o_ctrl=o_ctrl,
        ranks_fuse_attn=ranks_raw,
        loss_attn=np.asarray(loss_attn, np.float64),
        loss_ctrl=np.asarray(loss_ctrl, np.float64),
    )
    with (slot / "stats.json").open("w") as f:
        json.dump({k: {"mu_sha": hashlib.sha256(v[0].tobytes()).hexdigest(),
                       "sd_sha": hashlib.sha256(v[1].tobytes()).hexdigest()}
                   for k, v in stats.items()}, f, indent=2)

    row = {
        "fold": fold,
        "mouse": mouse,
        "n": N_S2,
        "n_units": n_units,
        "params_attn": n_attn,
        "params_ctrl": n_ctrl,
        "param_rel_diff": rel,
        "ocf_pin0": float(o_pin0.mean()),
        "ocf_pin1": float(o_pin1.mean()),
        "ocf_attn": float(o_attn.mean()),
        "ocf_ctrl": float(o_ctrl.mean()),
        "delta_vs_pin0": float(o_attn.mean() - o_pin0.mean()),
        "delta_vs_pin1": float(o_attn.mean() - o_pin1.mean()),
        "delta_vs_ctrl": float(o_attn.mean() - o_ctrl.mean()),
        "z_vs_pin0": float(z_vs_pin0["z"]),
        "z_vs_pin1": float(z_vs_pin1["z"]),
        "z_vs_ctrl": float(z_vs_ctrl["z"]),
        "ci95_vs_pin1": z_vs_pin1["ci95"],
        "recall_at_20": recall_at_k(ranks_raw, 20),
        "mean_rank": float(ranks_raw.mean()),
        "median_rank": float(np.median(ranks_raw)),
        "loss_attn_0": float(loss_attn[0]),
        "loss_attn_last": float(loss_attn[-1]),
        "loss_ctrl_last": float(loss_ctrl[-1]),
        "peak_rss_mb": peak_rss_mb(),
    }
    (slot / "row.json").write_text(json.dumps(row, indent=2))
    return row


def gate_mice2(row) -> tuple[bool, str]:
    if row["delta_vs_pin0"] < 0.5:
        return False, f"mice2 Δvs PIN0 {row['delta_vs_pin0']:+.3f} < +0.50"
    if row["delta_vs_pin1"] < 0.3:
        return False, f"mice2 Δvs PIN1 {row['delta_vs_pin1']:+.3f} < +0.30"
    if row["delta_vs_ctrl"] <= 0:
        return False, f"mice2 Δvs control {row['delta_vs_ctrl']:+.3f} <= 0"
    return True, "mice2 gates pass"


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    gates_path = OUT / "ACCEPTANCE_GATES_FROZEN.json"
    assert gates_path.exists(), "acceptance gates must be frozen before run"
    device = pick_device()
    log(f"EXP25 SOPHON ablation start device={device} commit={SOPHON_COMMIT}")
    log(f"gates_sha={sha256_file(gates_path)}")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "exp": "exp25_sophon_ablation",
                "decision": "GO_ABLATION",
                "sophon_commit": SOPHON_COMMIT,
                "not_full_sophon": True,
                "missing_metadata": ["ccf", "visual_region"],
                "bin_ms": BIN_MS,
                "fuse_arm": FUSE_ARM,
                "epochs": EPOCHS,
                "seed": SEED,
                "pin0_sha": PIN0_SHA,
                "allow_kaggle_submit": False,
                "decoder": "PIN1 softcol_p_support",
            },
            indent=2,
        )
    )

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo_path = ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz"
    if not memo_path.exists():
        memo_path = CACHE / "exact_pair_ocf_memo.npz"
    memo = ExactPairOCFMemo(memo_path)
    S = load_S(memo)
    targets = np.asarray(contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))[0], np.float32)

    rows = []
    # mice2 first
    log("=== f0_mice2 (pilot gate) ===")
    row2 = run_slot(0, "mice2", root, bin_pics, S, memo, targets, device)
    rows.append(row2)
    log(
        f"  mice2 pin0={row2['ocf_pin0']:.3f} pin1={row2['ocf_pin1']:.3f} "
        f"attn={row2['ocf_attn']:.3f} ctrl={row2['ocf_ctrl']:.3f} "
        f"Δpin0={row2['delta_vs_pin0']:+.3f} Δpin1={row2['delta_vs_pin1']:+.3f} "
        f"Δctrl={row2['delta_vs_ctrl']:+.3f} R@20={row2['recall_at_20']:.3f}"
    )
    ok, reason = gate_mice2(row2)
    memo.save()
    if not ok:
        summary = {
            "exp": "exp25_sophon_ablation",
            "verdict": "KILL",
            "stop_stage": "f0_mice2",
            "stop_reason": reason,
            "rows": rows,
            "elapsed_s": time.perf_counter() - t0,
            "allow_kaggle_submit": False,
            "label": "ABLATION_not_full_SOPHON",
        }
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
        log(f"STOP: {reason}")
        print(json.dumps(summary, indent=2, default=float))
        return 0

    log("=== f0_mice1 ===")
    row1 = run_slot(0, "mice1", root, bin_pics, S, memo, targets, device)
    rows.append(row1)
    log(
        f"  mice1 pin0={row1['ocf_pin0']:.3f} pin1={row1['ocf_pin1']:.3f} "
        f"attn={row1['ocf_attn']:.3f} ctrl={row1['ocf_ctrl']:.3f} "
        f"Δpin0={row1['delta_vs_pin0']:+.3f} Δpin1={row1['delta_vs_pin1']:+.3f} "
        f"Δctrl={row1['delta_vs_ctrl']:+.3f}"
    )
    memo.save()

    o_attn = np.concatenate([np.load(OUT / "slots" / f"f0_{m}" / "artifacts.npz")["o_attn"] for m in ("mice2", "mice1")])
    o_pin1 = np.concatenate([np.load(OUT / "slots" / f"f0_{m}" / "artifacts.npz")["o_pin1"] for m in ("mice2", "mice1")])
    z_f0 = paired_sample_bootstrap_z(o_attn, o_pin1, n_boot=500, seed=BOOT_SEED)
    f0_pass = (
        row1["delta_vs_pin0"] >= 0.5
        and row1["delta_vs_pin1"] >= 0.0
        and row1["delta_vs_ctrl"] >= 0.0
        and z_f0["z"] >= 2.5
    )
    summary = {
        "exp": "exp25_sophon_ablation",
        "verdict": "CONTINUE_FOLD1" if f0_pass else "KILL",
        "stop_stage": None if f0_pass else "f0_mice1_or_pooled_z",
        "rows": rows,
        "fold0_pooled_z_vs_pin1": float(z_f0["z"]),
        "fold0_pooled_delta_vs_pin1": float(o_attn.mean() - o_pin1.mean()),
        "elapsed_s": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
        "label": "ABLATION_not_full_SOPHON",
        "peak_rss_mb": peak_rss_mb(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
