#!/usr/bin/env python3
"""Exp17b (Codex follow-up): soft column balance P/=col**0.5 vs PIN0 Sinkhorn.

Same fitted Zi_f as Exp17 / PIN0; only Sinkhorn column step changes:
  hard: P /= col_sum
  soft: P /= col_sum**0.5
then row-normalize each iter. Support/MBR remain PIN0 (from Zi).
ALLOW_KAGGLE_SUBMIT=False. CPU. No submit.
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

# Reuse Exp17 builders
sys.path.insert(0, str(ROOT / "scripts"))
from run_exp17_t2_sk_rank_support import (  # noqa: E402
    ALPHA,
    EPOCHS,
    FEAT,
    FOLDS,
    HYBRID,
    K_ACT,
    N_S1,
    N_S2,
    N_S3,
    N_SK,
    PIN0_SHA,
    SEED,
    TAU_SK,
    TOP_M,
    W_3VIEW,
    build_view_pack,
    load_S,
    load_rc5,
    logits_for,
    mbr_from_support,
    prepare_Zi,
)
from siclink.autoresearch.closed_set_cv import CACHE, load_raw
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import contour_pca_targets

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp17b_soft_column_balance"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def sinkhorn_knopp(L, tau=TAU_SK, n_iters=N_SK, col_power=1.0):
    log_p = L / max(tau, 1e-6)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    P = np.exp(log_p)
    P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    for _ in range(n_iters):
        col = P.sum(axis=0, keepdims=True).clip(1e-12)
        P = P / (col ** float(col_power))
        P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def decode(Zi, classes, S, col_power):
    P = sinkhorn_knopp(Zi, col_power=col_power)
    pred, top, cand, post = mbr_from_support(P, classes, S, Zi)
    return pred, P


def run_slot(fold, mouse, root, bin_pics, S, memo, targets, device):
    proto = build_fold_protocol(root, fold=fold)
    n1 = sum(1 for it in proto["val_s1"] if it["mouse"] == mouse)
    n2 = sum(1 for it in proto["val_s2"] if it["mouse"] == mouse)
    n3 = sum(1 for it in proto["val_s3"] if it["mouse"] == mouse)
    assert (n1, n2, n3) == (N_S1, N_S2, N_S3)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
    yt = np.array([int(it["target"]) for it in items], np.int64)
    base_raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    rc5_raw = {k: load_rc5(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    pb = build_view_pack(base_raw, fit, targets, device)
    pr = build_view_pack(rc5_raw, fit, targets, device)
    classes = pb["classes"]
    Zi_f = (1.0 - ALPHA) * prepare_Zi(logits_for(pb, items, device)) + ALPHA * prepare_Zi(
        logits_for(pr, items, device)
    )
    pred_h, _ = decode(Zi_f, classes, S, col_power=1.0)
    pred_s, _ = decode(Zi_f, classes, S, col_power=0.5)
    o_h = eval_ocf_closed_bank(pred_h, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    o_s = eval_ocf_closed_bank(pred_s, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    zinfo = paired_sample_bootstrap_z(o_s, o_h, n_boot=500, seed=SEED + fold * 19)
    slot = OUT / "slots" / f"f{fold}_{mouse}"
    slot.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(slot / "paired_scores.npz", o_pin0=o_h, o_cand=o_s, yt=yt)
    return {
        "fold": fold,
        "mouse": mouse,
        "n": N_S2,
        "pin0_ocf": float(o_h.mean()),
        "cand_ocf": float(o_s.mean()),
        "delta": float(o_s.mean() - o_h.mean()),
        "z_cell": float(zinfo["z"]),
        "ci95": zinfo["ci95"],
        "pred_changed_frac": float((pred_h != pred_s).mean()),
    }


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log("Exp17b soft column balance col**0.5 vs PIN0 hard")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "exp": "exp17b_soft_column_balance",
                "col_power_cand": 0.5,
                "col_power_pin0": 1.0,
                "pin0_sha": PIN0_SHA,
                "allow_kaggle_submit": False,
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
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    targets = np.asarray(targets, np.float32)
    rows = []
    for fold in FOLDS:
        for mouse in ("mice1", "mice2"):
            log(f"=== f{fold}_{mouse} ===")
            row = run_slot(fold, mouse, root, bin_pics, S, memo, targets, device)
            log(f"  pin0={row['pin0_ocf']:.3f} soft={row['cand_ocf']:.3f} Δ={row['delta']:+.3f}")
            rows.append(row)
            memo.save()
            if fold == 0 and row["delta"] < 0:
                log("EARLY_STOP Fold-0 mouse regress")
                break
        else:
            if fold == 0 and float(np.mean([r["delta"] for r in rows if r["fold"] == 0])) <= 0:
                log("EARLY_STOP Fold-0 pooled ≤0")
                break
            continue
        break
    o_c = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_cand"] for r in rows])
    o_p = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_pin0"] for r in rows])
    z = paired_sample_bootstrap_z(o_c, o_p, n_boot=500, seed=2)
    delta = float(np.mean([r["delta"] for r in rows]))
    per_fold = {f: float(np.mean([r["delta"] for r in rows if r["fold"] == f])) for f in sorted({r["fold"] for r in rows})}
    mouse_d = {m: float(np.mean([r["delta"] for r in rows if r["mouse"] == m])) for m in ("mice1", "mice2") if any(r["mouse"] == m for r in rows)}
    full = len(rows) == 4
    gates = {
        "delta_T2_ge_0.30": delta >= 0.30,
        "em_ge_0.10": (delta / 3) >= 0.10,
        "z_ge_2.5": z["z"] >= 2.5,
        "per_fold_positive": all(v > 0 for v in per_fold.values()) if per_fold else False,
        "no_mouse_regression": all(v >= 0 for v in mouse_d.values()) if mouse_d else False,
        "each_fold_mouse_nonneg": all(r["delta"] >= 0 for r in rows),
        "full_2fold_both_mice": full,
    }
    promote = full and all(gates.values())
    summary = {
        "exp": "exp17b_soft_column_balance",
        "rows": rows,
        "delta_T2": delta,
        "em_delta_proj": delta / 3.0,
        "per_fold_delta": per_fold,
        "mouse_delta": mouse_d,
        "pooled_z": float(z["z"]),
        "gates": gates,
        "promote": promote,
        "verdict": "PIN_LOCAL" if promote else "KILL",
        "allow_kaggle_submit": False,
        "pin0_sha": PIN0_SHA,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
