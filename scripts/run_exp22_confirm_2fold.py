#!/usr/bin/env python3
"""Exp22 confirmation: 2-fold × both mice vs rebuilt PIN1 (Codex #6).

Requires pilot pass already. Promote PIN2 if ΔT2≥0.30 vs rebuild, z≥2.5,
both folds+, no cell regress, and each cell also ≥ archived PIN1 where available.
ALLOW_KAGGLE_SUBMIT=False.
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

from run_exp22_t2_session_input_residual import (
    ALPHA,
    ARCHIVED_PIN1_F0M1,
    N_S1,
    N_S2,
    N_S3,
    PIN0_SHA,
    SEED,
    W_3VIEW,
    decode_pin1,
    explode_with_session,
    load_S,
    load_rc5,
    logits_for,
    pick_device,
    prepare_Zi,
    rg_logits_sess,
    train_rg_with_sess,
)
from siclink.autoresearch.closed_set_cv import CACHE, blend, load_raw, pool
from siclink.exp03_model import adapter_logits
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import contour_pca_targets, embed_whitened, rank_gauss_block
from run_exp17_t2_sk_rank_support import build_view_pack

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp22_t2_session_input_residual"
FOLDS = (0, 1)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    with (OUT / "confirm.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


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
    pb = build_view_pack(base_raw, fit, targets, torch.device("cpu"))
    pr = build_view_pack(rc5_raw, fit, targets, torch.device("cpu"))
    Zi_pin1 = (1.0 - ALPHA) * prepare_Zi(logits_for(pb, items, torch.device("cpu"))) + ALPHA * prepare_Zi(
        logits_for(pr, items, torch.device("cpu"))
    )
    pred_pin1 = decode_pin1(Zi_pin1, pb["classes"], S)
    o_pin1 = eval_ocf_closed_bank(pred_pin1, yt, bin_pics, memo, n_workers=1).astype(np.float64)

    Xrg, y, sess = explode_with_session(pb["rg"], fit)
    Zw_fit = embed_whitened(pb["st"], Xrg).astype(np.float32)
    sess_mod, adapter, classes, sess_ids, s2i, losses, n_params = train_rg_with_sess(
        Zw_fit, y, sess, targets, device
    )
    Xr = np.stack([pool(pb["rg"], it, huber=True) for it in items]).astype(np.float32)
    Zw_val = embed_whitened(pb["st"], Xr).astype(np.float32)
    si_val = np.zeros(len(items), np.int64)
    L_rg = rg_logits_sess(sess_mod, adapter, Zw_val, si_val, targets, classes, device, mean_gain=True)
    Xc = np.stack([pool(pb["cz"], it, huber=True) for it in items]).astype(np.float32)
    L_cz = adapter_logits(pb["model_cz"], embed_whitened(pb["st_cz"], Xc), pb["p_cz"], torch.device("cpu"))
    L_lda = Zw_val @ pb["st"]["centroids_n"].T
    L_base = blend([L_rg, L_cz, L_lda], W_3VIEW)
    Zi_cand = (1.0 - ALPHA) * prepare_Zi(L_base) + ALPHA * prepare_Zi(logits_for(pr, items, torch.device("cpu")))
    pred_c = decode_pin1(Zi_cand, pb["classes"], S)
    o_c = eval_ocf_closed_bank(pred_c, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    slot = OUT / "slots" / f"f{fold}_{mouse}"
    slot.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(slot / "paired_scores.npz", o_pin1=o_pin1, o_cand=o_c, yt=yt)
    torch.save({"sess": sess_mod.state_dict(), "adapter": adapter.state_dict(), "sess_ids": sess_ids, "losses": losses}, slot / "model.pt")
    return {
        "fold": fold,
        "mouse": mouse,
        "n": N_S2,
        "pin1_rebuild_ocf": float(o_pin1.mean()),
        "cand_ocf": float(o_c.mean()),
        "delta": float(o_c.mean() - o_pin1.mean()),
        "params": int(n_params),
        "loss_end": losses[-1],
    }


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "confirm.log").write_text("")
    pilot = json.loads((OUT / "summary.json").read_text())
    assert pilot.get("pilot_pass"), "pilot must pass before confirm"
    device = pick_device()
    log(f"Exp22 confirm 2-fold device={device}")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(
        (ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz")
        if (ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz").exists()
        else CACHE / "exact_pair_ocf_memo.npz"
    )
    S = load_S(memo)
    targets = np.asarray(contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))[0], np.float32)

    rows = []
    # reuse pilot f0_mice1 if present
    pslot = OUT / "slots" / "f0_mice1" / "paired_scores.npz"
    if pslot.exists():
        z = np.load(pslot)
        rows.append(
            {
                "fold": 0,
                "mouse": "mice1",
                "n": N_S2,
                "pin1_rebuild_ocf": float(z["o_pin1"].mean()),
                "cand_ocf": float(z["o_cand"].mean()),
                "delta": float(z["o_cand"].mean() - z["o_pin1"].mean()),
                "params": pilot.get("params"),
                "loss_end": pilot.get("loss_end"),
                "reused_pilot": True,
            }
        )
        log(f"reuse pilot f0_mice1 Δ={rows[-1]['delta']:+.3f}")

    for fold in FOLDS:
        for mouse in ("mice1", "mice2"):
            if fold == 0 and mouse == "mice1" and rows and rows[0].get("reused_pilot"):
                continue
            log(f"=== f{fold}_{mouse} ===")
            row = run_slot(fold, mouse, root, bin_pics, S, memo, targets, device)
            log(f"  pin1={row['pin1_rebuild_ocf']:.3f} cand={row['cand_ocf']:.3f} Δ={row['delta']:+.3f}")
            rows.append(row)
            memo.save()
            if row["delta"] < 0:
                log("EARLY_STOP cell regress")
                break
        else:
            continue
        break

    o_c = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_cand"] for r in rows])
    o_p = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_pin1"] for r in rows])
    z = paired_sample_bootstrap_z(o_c, o_p, n_boot=500, seed=3)
    delta = float(np.mean([r["delta"] for r in rows]))
    per_fold = {f: float(np.mean([r["delta"] for r in rows if r["fold"] == f])) for f in sorted({r["fold"] for r in rows})}
    mouse_d = {m: float(np.mean([r["delta"] for r in rows if r["mouse"] == m])) for m in ("mice1", "mice2") if any(r["mouse"] == m for r in rows)}
    full = len(rows) == 4
    # also require f0_mice1 cand >= archived
    f0m1 = next(r for r in rows if r["fold"] == 0 and r["mouse"] == "mice1")
    gates = {
        "delta_T2_ge_0.30": delta >= 0.30,
        "em_ge_0.10": (delta / 3) >= 0.10,
        "z_ge_2.5": z["z"] >= 2.5,
        "per_fold_positive": all(v > 0 for v in per_fold.values()) if per_fold else False,
        "no_mouse_regression": all(v >= 0 for v in mouse_d.values()) if mouse_d else False,
        "each_cell_nonneg": all(r["delta"] >= 0 for r in rows),
        "full_2fold": full,
        "f0_mice1_above_archived": f0m1["cand_ocf"] >= ARCHIVED_PIN1_F0M1,
    }
    promote = full and all(gates.values())
    summary = {
        "exp": "exp22_t2_session_input_residual",
        "phase": "confirm_2fold",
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
        "pin1_parent": "PIN1_LOCAL_CV_EXP17C",
        "elapsed_s": time.perf_counter() - t0,
        "device": str(device),
    }
    (OUT / "confirm_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    # update main summary to final
    (OUT / "summary.json").write_text(json.dumps({**pilot, **{k: summary[k] for k in summary if k != "rows"}, "rows": rows, "pilot": pilot}, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
