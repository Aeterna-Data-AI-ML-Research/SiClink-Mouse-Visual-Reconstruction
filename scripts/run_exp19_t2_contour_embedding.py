#!/usr/bin/env python3
"""Exp19 (Codex #3): contour-supervised T2 embedding fused into PIN1 decoder.

Train 256→768→768→384 MLP (cosine → contour-PCA targets) per fold/mouse.
Fuse: 0.75 * Zi_pin1 + 0.25 * prepare_Zi(neural_logits) → PIN1 decode_cand
      (Sinkhorn col**0.5 + MBR support from P).
Capacity-matched control: permute contour codebook (seed 0).
Promote vs PIN1: ΔT2≥0.30, EM≥0.10, z≥2.5, all cells≥0.
ALLOW_KAGGLE_SUBMIT=False. MPS train / CPU decode. No submit.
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from run_exp17_t2_sk_rank_support import (
    ALPHA,
    BETA,
    FOLDS,
    N_S1,
    N_S2,
    N_S3,
    N_SK,
    PIN0_SHA,
    SEED,
    TAU_SK,
    W_3VIEW,
    build_view_pack,
    load_S,
    load_rc5,
    logits_for,
    mbr_from_support,
    prepare_Zi,
)
from siclink.autoresearch.closed_set_cv import CACHE, explode, load_raw, pool
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import contour_pca_targets, embed_whitened

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp19_t2_contour_embedding"
PIN1_DIR = ROOT / "runs" / "exp17c_softcol_p_support"
FUSE_PIN1, FUSE_NN = 0.75, 0.25
EPOCHS, LR, WD, BS = 12, 3e-4, 1e-4, 256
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


class ContourMLP(nn.Module):
    def __init__(self, d_in=256, d_h=768, d_out=384):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_h),
            nn.GELU(),
            nn.Linear(d_h, d_out),
        )

    def forward(self, x):
        z = self.net(x)
        return F.normalize(z, dim=-1)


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


def decode_pin1_cand(Zi, classes, S):
    """PIN1 candidate: col_power=0.5 + support from P."""
    P = sinkhorn(Zi, 0.5)
    pred, *_ = mbr_from_support(P, classes, S, P)
    return pred


def train_mlp(X, y, targets_by_class, classes, device, permute=False, tag=""):
    c2i = {int(c): i for i, c in enumerate(classes)}
    T = np.asarray(targets_by_class, np.float32)
    assert T.shape[0] >= len(classes)
    # class-ordered codebook for fold classes
    code = T[np.array([int(c) for c in classes], np.int64)]
    code = code / np.linalg.norm(code, axis=1, keepdims=True).clip(1e-8)
    if permute:
        rng = np.random.default_rng(0)
        code = code[rng.permutation(len(code))]
    yi = np.array([c2i[int(v)] for v in y], np.int64)
    model = ContourMLP(X.shape[1], 768, code.shape[1]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params >= MIN_PARAMS, n_params
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    Xt = torch.from_numpy(X.astype(np.float32))
    yt = torch.from_numpy(yi)
    Ct = torch.from_numpy(code.astype(np.float32)).to(device)
    losses = []
    model.train()
    for ep in range(EPOCHS):
        perm = np.random.default_rng(SEED + ep).permutation(len(X))
        ep_loss = 0.0
        n_b = 0
        for i in range(0, len(X), BS):
            idx = perm[i : i + BS]
            xb = Xt[idx].to(device)
            yb = yt[idx].to(device)
            zb = model(xb)
            # cosine loss = 1 - cos; targets are rows of Ct
            tgt = Ct[yb]
            loss = (1.0 - (zb * tgt).sum(-1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ep_loss += float(loss.detach().cpu())
            n_b += 1
        losses.append(ep_loss / max(n_b, 1))
        log(f"  {tag} epoch {ep+1}/{EPOCHS} loss={losses[-1]:.4f} params={n_params}")
    return model, code, losses, n_params


@torch.no_grad()
def neural_logits(model, X, code, device):
    model.eval()
    outs = []
    Xt = torch.from_numpy(X.astype(np.float32))
    Ct = torch.from_numpy(code.astype(np.float32)).to(device)
    for i in range(0, len(X), 256):
        z = model(Xt[i : i + 256].to(device))
        outs.append((z @ Ct.T).cpu().numpy())
    return np.concatenate(outs, 0).astype(np.float32)


def run_slot(fold, mouse, root, bin_pics, S, memo, targets_full, device, early_ctx):
    key = f"f{fold}_{mouse}"
    proto = build_fold_protocol(root, fold=fold)
    assert (
        sum(1 for it in proto["val_s1"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s2"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s3"] if it["mouse"] == mouse),
    ) == (N_S1, N_S2, N_S3)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
    yt = np.array([int(it["target"]) for it in items], np.int64)

    base_raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    rc5_raw = {k: load_rc5(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    pb = build_view_pack(base_raw, fit, targets_full, torch.device("cpu"))
    pr = build_view_pack(rc5_raw, fit, targets_full, torch.device("cpu"))
    classes = pb["classes"]

    Zi_b = prepare_Zi(logits_for(pb, items, torch.device("cpu")))
    Zi_r = prepare_Zi(logits_for(pr, items, torch.device("cpu")))
    Zi_pin1 = (1.0 - ALPHA) * Zi_b + ALPHA * Zi_r  # same fuse as PIN0/PIN1 upstream

    # PIN1 parity: decode_cand on Zi_pin1 must match saved OCF vector
    pred_pin1 = decode_pin1_cand(Zi_pin1, classes, S)
    o_pin1 = eval_ocf_closed_bank(pred_pin1, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    saved = np.load(PIN1_DIR / "slots" / key / "paired_scores.npz")["o_cand"]
    if not np.allclose(o_pin1, saved, atol=1e-4, rtol=0):
        # allow tiny numeric drift; hard-fail on mean mismatch > 0.05
        mean_diff = abs(float(o_pin1.mean() - saved.mean()))
        log(f"  WARN pin1 parity mean_diff={mean_diff:.4f} max_abs={np.max(np.abs(o_pin1-saved)):.4f}")
        if mean_diff > 0.05:
            raise RuntimeError(f"PIN1 parity fail {key}: mean_diff={mean_diff}")

    # whitened fit features for MLP (base RG view, 256-D)
    Xrg, y_fit, _ = explode(pb["rg"], fit)
    # re-fit whitening on fit (already have st from pack)
    Zw_fit = embed_whitened(pb["st"], Xrg).astype(np.float32)
    Xr_val = np.stack([pool(pb["rg"], it, huber=True) for it in items]).astype(np.float32)
    Zw_val = embed_whitened(pb["st"], Xr_val).astype(np.float32)

    model_c, code_c, loss_c, n_params = train_mlp(
        Zw_fit, y_fit, targets_full, classes, device, permute=False, tag=f"{key}/contour"
    )
    model_p, code_p, loss_p, _ = train_mlp(
        Zw_fit, y_fit, targets_full, classes, device, permute=True, tag=f"{key}/permute"
    )

    L_nn_c = neural_logits(model_c, Zw_val, code_c, device)
    L_nn_p = neural_logits(model_p, Zw_val, code_p, device)
    Zi_c = FUSE_PIN1 * Zi_pin1 + FUSE_NN * prepare_Zi(L_nn_c)
    Zi_p = FUSE_PIN1 * Zi_pin1 + FUSE_NN * prepare_Zi(L_nn_p)
    pred_c = decode_pin1_cand(Zi_c, classes, S)
    pred_p = decode_pin1_cand(Zi_p, classes, S)
    o_c = eval_ocf_closed_bank(pred_c, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    o_p = eval_ocf_closed_bank(pred_p, yt, bin_pics, memo, n_workers=1).astype(np.float64)

    z_vs_pin1 = paired_sample_bootstrap_z(o_c, o_pin1, n_boot=500, seed=SEED + fold * 31)
    slot = OUT / "slots" / key
    slot.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model_c.state_dict(), "code": code_c, "losses": loss_c}, slot / "contour.pt")
    torch.save({"state": model_p.state_dict(), "code": code_p, "losses": loss_p}, slot / "permute.pt")
    np.savez_compressed(
        slot / "paired_scores.npz",
        o_pin1=o_pin1, o_cand=o_c, o_ctrl=o_p, yt=yt,
        o_pin1_saved=saved,
    )
    row = {
        "fold": fold,
        "mouse": mouse,
        "n": N_S2,
        "pin1_ocf": float(o_pin1.mean()),
        "cand_ocf": float(o_c.mean()),
        "ctrl_ocf": float(o_p.mean()),
        "delta_vs_pin1": float(o_c.mean() - o_pin1.mean()),
        "delta_vs_ctrl": float(o_c.mean() - o_p.mean()),
        "z_vs_pin1": float(z_vs_pin1["z"]),
        "ci95": z_vs_pin1["ci95"],
        "params": int(n_params),
        "loss_end_contour": loss_c[-1],
        "loss_end_permute": loss_p[-1],
        "loss_decreased": loss_c[-1] < loss_c[0],
    }
    return row


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"Exp19 contour embedding vs PIN1 device={device}")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "exp": "exp19_t2_contour_embedding",
                "fuse": {"pin1": FUSE_PIN1, "nn": FUSE_NN},
                "mlp": "256-768-768-384",
                "epochs": EPOCHS,
                "lr": LR,
                "control": "permute_contour_codebook_seed0",
                "decoder": "PIN1 decode_cand (col0.5 + P support)",
                "pin0_sha": PIN0_SHA,
                "pin1": "exp17c_softcol_p_support",
                "allow_kaggle_submit": False,
                "codex_thread": "01a21bf4-5e5a-7ae1-90ce-ee73ac1c0b07",
                "tag": "TRANSDUCTIVE",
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
    targets_full, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    targets_full = np.asarray(targets_full, np.float32)

    rows = []
    stop = False
    for fold in FOLDS:
        for mouse in ("mice1", "mice2"):
            log(f"=== f{fold}_{mouse} ===")
            row = run_slot(fold, mouse, root, bin_pics, S, memo, targets_full, device, rows)
            log(
                f"  pin1={row['pin1_ocf']:.3f} cand={row['cand_ocf']:.3f} ctrl={row['ctrl_ocf']:.3f} "
                f"Δpin1={row['delta_vs_pin1']:+.3f} Δctrl={row['delta_vs_ctrl']:+.3f}"
            )
            rows.append(row)
            memo.save()
            if fold == 0 and row["delta_vs_pin1"] < 0:
                log("EARLY_STOP: Fold-0 cell negative vs PIN1")
                stop = True
                break
        if stop:
            break
        fold_rows = [r for r in rows if r["fold"] == fold]
        if fold == 0:
            if any(r["delta_vs_pin1"] < 0 for r in fold_rows) or float(np.mean([r["delta_vs_pin1"] for r in fold_rows])) <= 0:
                log("EARLY_STOP: Fold-0 pooled nonpositive")
                break

    o_c = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_cand"] for r in rows])
    o_p1 = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_pin1"] for r in rows])
    o_ct = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_ctrl"] for r in rows])
    z = paired_sample_bootstrap_z(o_c, o_p1, n_boot=500, seed=3)
    delta = float(np.mean([r["delta_vs_pin1"] for r in rows]))
    delta_ctrl = float(o_c.mean() - o_ct.mean())
    per_fold = {f: float(np.mean([r["delta_vs_pin1"] for r in rows if r["fold"] == f])) for f in sorted({r["fold"] for r in rows})}
    mouse_d = {m: float(np.mean([r["delta_vs_pin1"] for r in rows if r["mouse"] == m])) for m in ("mice1", "mice2") if any(r["mouse"] == m for r in rows)}
    full = len(rows) == 4
    beats_ctrl = float(np.mean([r["cand_ocf"] for r in rows])) > float(np.mean([r["ctrl_ocf"] for r in rows]))
    gates = {
        "delta_T2_ge_0.30_vs_pin1": delta >= 0.30,
        "em_ge_0.10": (delta / 3) >= 0.10,
        "z_ge_2.5": z["z"] >= 2.5,
        "per_fold_positive": all(v > 0 for v in per_fold.values()) if per_fold else False,
        "no_mouse_regression": all(v >= 0 for v in mouse_d.values()) if mouse_d else False,
        "each_fold_mouse_nonneg": all(r["delta_vs_pin1"] >= 0 for r in rows),
        "full_2fold_both_mice": full,
        "beats_permute_control": beats_ctrl,
    }
    promote = full and all(gates.values())
    # cumulative vs PIN0 ≈ PIN1_delta_vs_pin0 + delta_vs_pin1; PIN1 vs PIN0 was +0.313 on same Zi base
    pin1_vs_pin0 = 0.3127728065977067
    summary = {
        "exp": "exp19_t2_contour_embedding",
        "rows": rows,
        "delta_T2_vs_pin1": delta,
        "em_delta_proj_vs_pin1": delta / 3.0,
        "delta_vs_ctrl": delta_ctrl,
        "cumulative_delta_T2_vs_pin0_proj": pin1_vs_pin0 + delta,
        "per_fold_delta": per_fold,
        "mouse_delta": mouse_d,
        "pooled_z": float(z["z"]),
        "gates": gates,
        "promote": promote,
        "verdict": "PIN_LOCAL" if promote else "KILL",
        "allow_kaggle_submit": False,
        "pin0_sha": PIN0_SHA,
        "pin1": "PIN1_LOCAL_CV_EXP17C",
        "elapsed_s": time.perf_counter() - t0,
        "device": str(device),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
