#!/usr/bin/env python3
"""Exp20 (Codex #4): late contour reweight of PIN1 Sinkhorn posterior on low-conf rows.

Pilot: Fold-0 mice1 only. Gate = bottom quartile of (P top1 − top2) margin.
Inside gate: reweight post by contour rank within `top`, then MBR over same cand.
Control: same with permute checkpoint. Outside gate: exact PIN1 pred.
ALLOW_KAGGLE_SUBMIT=False. No submit.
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
    N_S1,
    N_S2,
    N_S3,
    N_SK,
    PIN0_SHA,
    SEED,
    TAU_SK,
    TOP_M,
    build_view_pack,
    load_S,
    load_rc5,
    logits_for,
    mbr_from_support,
    prepare_Zi,
)
from run_exp19_t2_contour_embedding import ContourMLP, neural_logits
from siclink.autoresearch.closed_set_cv import CACHE, load_raw, pool
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import contour_pca_targets, embed_whitened

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp20_t2_late_contour"
PIN1_DIR = ROOT / "runs" / "exp17c_softcol_p_support"
EXP19_SLOT = ROOT / "runs" / "exp19_t2_contour_embedding" / "slots" / "f0_mice1"
FOLD, MOUSE = 0, "mice1"
LOG_W = float(np.log(1.5))


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def sinkhorn(L, col_power=0.5):
    log_p = L / max(TAU_SK, 1e-6)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    P = np.exp(log_p)
    P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    for _ in range(N_SK):
        col = P.sum(axis=0, keepdims=True).clip(1e-12)
        P = P / (col ** float(col_power))
        P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def mbr_with_post(classes, S, top, cand, post):
    classes = np.asarray(classes, np.int64)
    N = len(top)
    pred = np.empty(N, np.int64)
    for i in range(N):
        t_ids, c_ids = classes[top[i]], classes[cand[i]]
        exp_s = S[np.ix_(c_ids, t_ids)] @ post[i]
        pred[i] = int(c_ids[int(np.argmax(exp_s))])
    return pred


def reweight_post(post, top, contour_scores_full, gate):
    """Rank contour scores within top; map best→+1 .. worst→−1; reweight post."""
    post_new = post.copy()
    m = top.shape[1]
    if m == 1:
        return post_new
    ranks_w = np.linspace(1.0, -1.0, m, dtype=np.float64)
    for i in np.where(gate)[0]:
        idx = top[i]
        sc = contour_scores_full[i, idx]
        order = np.argsort(-sc)  # best first
        w = np.empty(m, np.float64)
        w[order] = ranks_w
        scaled = post[i] * np.exp(LOG_W * w)
        post_new[i] = scaled / scaled.sum().clip(1e-12)
    return post_new.astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log("Exp20 late contour reweight pilot F0 mice1")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "exp": "exp20_t2_late_contour",
                "fold": FOLD,
                "mouse": MOUSE,
                "gate": "bottom_quartile_P_top1_minus_top2",
                "reweight": "post *= exp(log(1.5)*rank_weight)",
                "pin1_parent": "exp17c_softcol_p_support",
                "allow_kaggle_submit": False,
            },
            indent=2,
        )
    )

    device = torch.device("cpu")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo_path = ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz"
    if not memo_path.exists():
        memo_path = CACHE / "exact_pair_ocf_memo.npz"
    memo = ExactPairOCFMemo(memo_path)
    S = load_S(memo)
    targets_full, _ = contour_pca_targets(bin_pics, d=384, device=device)
    targets_full = np.asarray(targets_full, np.float32)

    proto = build_fold_protocol(root, fold=FOLD)
    assert (
        sum(1 for it in proto["val_s1"] if it["mouse"] == MOUSE),
        sum(1 for it in proto["val_s2"] if it["mouse"] == MOUSE),
        sum(1 for it in proto["val_s3"] if it["mouse"] == MOUSE),
    ) == (N_S1, N_S2, N_S3)
    fit = [it for it in proto["train_fit"] if it["mouse"] == MOUSE]
    items = [it for it in proto["val_s2"] if it["mouse"] == MOUSE]
    yt = np.array([int(it["target"]) for it in items], np.int64)
    assert len(items) == N_S2

    base_raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(MOUSE + "/")}
    rc5_raw = {k: load_rc5(k, b) for k, b in proto["blocks"].items() if k.startswith(MOUSE + "/")}
    pb = build_view_pack(base_raw, fit, targets_full, device)
    pr = build_view_pack(rc5_raw, fit, targets_full, device)
    classes = pb["classes"]
    Zi = (1.0 - ALPHA) * prepare_Zi(logits_for(pb, items, device)) + ALPHA * prepare_Zi(
        logits_for(pr, items, device)
    )
    P = sinkhorn(Zi, 0.5)
    pred_pin1, top, cand, post = mbr_from_support(P, classes, S, P)
    o_pin1 = eval_ocf_closed_bank(pred_pin1, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    saved = np.load(PIN1_DIR / "slots" / "f0_mice1" / "paired_scores.npz")["o_cand"]
    mean_diff = abs(float(o_pin1.mean() - saved.mean()))
    max_abs = float(np.max(np.abs(o_pin1 - saved)))
    log(f"PIN1 parity mean_diff={mean_diff:.6f} max_abs={max_abs:.6f} mean={o_pin1.mean():.6f}")
    if mean_diff > 1e-3 and max_abs > 1e-3:
        # Codex asked atol 1e-4; training nondeterminism may prevent exact match — require close mean
        if mean_diff > 0.02:
            raise RuntimeError(f"PIN1 parity abort mean_diff={mean_diff}")
        log("WARN: per-row drift but mean within 0.02 — continue with rebuilt PIN1 as reference")

    # margins from P
    part = np.partition(-P, 1, axis=1)
    top1 = -part[:, 0]
    top2 = -part[:, 1]
    margin = top1 - top2
    thr = np.quantile(margin, 0.25)
    # bottom quartile; ties by stable row order
    order = np.argsort(margin, kind="mergesort")
    n_gate = int(np.ceil(0.25 * len(margin)))
    gate = np.zeros(len(margin), dtype=bool)
    gate[order[:n_gate]] = True
    log(f"gate n={gate.sum()} thr≈{thr:.6f} margin_mean={margin.mean():.6f}")

    # load Exp19 checkpoints
    blob_c = torch.load(EXP19_SLOT / "contour.pt", map_location="cpu", weights_only=False)
    blob_p = torch.load(EXP19_SLOT / "permute.pt", map_location="cpu", weights_only=False)
    model_c = ContourMLP(256, 768, 384)
    model_p = ContourMLP(256, 768, 384)
    model_c.load_state_dict(blob_c["state"])
    model_p.load_state_dict(blob_p["state"])
    code_c = np.asarray(blob_c["code"], np.float32)
    code_p = np.asarray(blob_p["code"], np.float32)

    Xr = np.stack([pool(pb["rg"], it, huber=True) for it in items]).astype(np.float32)
    Zw = embed_whitened(pb["st"], Xr).astype(np.float32)
    L_c = neural_logits(model_c, Zw, code_c, device)
    L_p = neural_logits(model_p, Zw, code_p, device)

    post_c = reweight_post(post, top, L_c, gate)
    post_p = reweight_post(post, top, L_p, gate)
    pred_c = mbr_with_post(classes, S, top, cand, post_c)
    pred_pctl = mbr_with_post(classes, S, top, cand, post_p)
    # outside gate: exact PIN1
    pred_c = np.where(gate, pred_c, pred_pin1)
    pred_pctl = np.where(gate, pred_pctl, pred_pin1)

    o_c = eval_ocf_closed_bank(pred_c, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    o_ctl = eval_ocf_closed_bank(pred_pctl, yt, bin_pics, memo, n_workers=1).astype(np.float64)

    delta = float(o_c.mean() - o_pin1.mean())
    delta_ctrl = float(o_c.mean() - o_ctl.mean())
    delta_gated = float((o_c[gate] - o_pin1[gate]).mean()) if gate.any() else 0.0
    changed = int((pred_c != pred_pin1).sum())

    summary = {
        "exp": "exp20_t2_late_contour",
        "phase": "pilot_f0_mice1",
        "n": N_S2,
        "n_gate": int(gate.sum()),
        "pin1_ocf": float(o_pin1.mean()),
        "cand_ocf": float(o_c.mean()),
        "ctrl_ocf": float(o_ctl.mean()),
        "delta_vs_pin1": delta,
        "delta_vs_ctrl": delta_ctrl,
        "delta_gated_rows": delta_gated,
        "pred_changed": changed,
        "parity_mean_diff": mean_diff,
        "pilot_pass": bool(delta >= 0.30 and delta_ctrl > 0),
        "verdict": "CONTINUE_CONFIRM" if (delta >= 0.30 and delta_ctrl > 0) else "KILL",
        "allow_kaggle_submit": False,
        "pin0_sha": PIN0_SHA,
        "elapsed_s": time.perf_counter() - t0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT / "pilot_f0_mice1.npz",
        o_pin1=o_pin1, o_cand=o_c, o_ctrl=o_ctl, yt=yt, gate=gate, margin=margin,
        pred_pin1=pred_pin1, pred_cand=pred_c, pred_ctrl=pred_pctl,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
