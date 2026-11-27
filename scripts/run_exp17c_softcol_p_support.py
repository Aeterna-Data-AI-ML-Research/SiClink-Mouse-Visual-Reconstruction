#!/usr/bin/env python3
"""Exp17c (Codex): soft column balance + MBR support from P vs PIN0.

PIN0: hard col (power=1) + support from Zi.
Cand: soft col (power=0.5) + support from resulting P.
Frozen before scoring. 2-fold both mice. ALLOW_KAGGLE_SUBMIT=False.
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

from run_exp17_t2_sk_rank_support import (
    ALPHA,
    FOLDS,
    N_S1,
    N_S2,
    N_S3,
    N_SK,
    PIN0_SHA,
    SEED,
    TAU_SK,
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
OUT = ROOT / "runs" / "exp17c_softcol_p_support"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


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


def decode_cand(Zi, classes, S):
    P = sinkhorn(Zi, 0.5)
    pred, *_ = mbr_from_support(P, classes, S, P)
    return pred


def run_slot(fold, mouse, root, bin_pics, S, memo, targets, device):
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
    pb = build_view_pack(base_raw, fit, targets, device)
    pr = build_view_pack(rc5_raw, fit, targets, device)
    Zi_f = (1.0 - ALPHA) * prepare_Zi(logits_for(pb, items, device)) + ALPHA * prepare_Zi(
        logits_for(pr, items, device)
    )
    classes = pb["classes"]
    pred_p = decode_pin0(Zi_f, classes, S)
    pred_c = decode_cand(Zi_f, classes, S)
    o_p = eval_ocf_closed_bank(pred_p, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    o_c = eval_ocf_closed_bank(pred_c, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    z = paired_sample_bootstrap_z(o_c, o_p, n_boot=500, seed=SEED + fold * 23)
    slot = OUT / "slots" / f"f{fold}_{mouse}"
    slot.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(slot / "paired_scores.npz", o_pin0=o_p, o_cand=o_c, yt=yt)
    return {
        "fold": fold,
        "mouse": mouse,
        "n": N_S2,
        "pin0_ocf": float(o_p.mean()),
        "cand_ocf": float(o_c.mean()),
        "delta": float(o_c.mean() - o_p.mean()),
        "z_cell": float(z["z"]),
        "ci95": z["ci95"],
        "pred_changed_frac": float((pred_p != pred_c).mean()),
    }


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log("Exp17c softcol + P-support vs PIN0 (Codex frozen combo)")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "exp": "exp17c_softcol_p_support",
                "pin0": "col_power=1 + support_Zi",
                "cand": "col_power=0.5 + support_P",
                "frozen_before_scoring": True,
                "pin0_sha": PIN0_SHA,
                "allow_kaggle_submit": False,
                "codex_thread": "review_02",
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
    targets = np.asarray(contour_pca_targets(bin_pics, d=384, device=device)[0], np.float32)
    rows = []
    for fold in FOLDS:
        for mouse in ("mice1", "mice2"):
            log(f"=== f{fold}_{mouse} ===")
            row = run_slot(fold, mouse, root, bin_pics, S, memo, targets, device)
            log(f"  pin0={row['pin0_ocf']:.3f} cand={row['cand_ocf']:.3f} Δ={row['delta']:+.3f}")
            rows.append(row)
            memo.save()
            if fold == 0 and row["delta"] < 0:
                log("EARLY_STOP")
                break
        else:
            if fold == 0 and float(np.mean([r["delta"] for r in rows if r["fold"] == 0])) <= 0:
                log("EARLY_STOP fold0 pooled")
                break
            continue
        break
    o_c = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_cand"] for r in rows])
    o_p = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_pin0"] for r in rows])
    z = paired_sample_bootstrap_z(o_c, o_p, n_boot=500, seed=3)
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
        "exp": "exp17c_softcol_p_support",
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
        "next_if_kill": "contour_supervised_T2_embedding",
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
