#!/usr/bin/env python3
"""PIN1 reproducibility diagnostics (Codex review_01).

Stage A: identity/scoring without fitting.
Stage B: one CPU rebuild of requested cells; shared Zi → PIN0 vs PIN1 Δ.
Stage C: optional 4-cell gate check.

ALLOW_KAGGLE_SUBMIT=False. No hyperparam search. No SOPHON.
"""
from __future__ import annotations

import argparse
import hashlib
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
    N_S1,
    N_S2,
    N_S3,
    PIN0_SHA,
    SEED,
    W_3VIEW,
    build_view_pack,
    load_S,
    load_rc5,
    logits_for,
    mbr_from_support,
    prepare_Zi,
)
from run_exp17c_softcol_p_support import decode_cand, decode_pin0, sinkhorn
from siclink.autoresearch.closed_set_cv import CACHE, blend, load_raw, pool
from siclink.exp03_model import adapter_logits
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import contour_pca_targets, embed_whitened

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "pin1_repro_2026-11-27"
PIN1_DIR = ROOT / "runs" / "exp17c_softcol_p_support"
EXP23_S = ROOT / "runs" / "exp23_t2_session_shift_aug" / "S_pinned.npz"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_arr(a: np.ndarray) -> str:
    return sha_bytes(np.ascontiguousarray(a).tobytes())


def stage_a_identities() -> dict:
    """Codex step 1: identities and scoring without fitting."""
    out = {"stage": "A_identities"}
    # Archive payloads
    cells = {}
    for fold in (0, 1):
        for mouse in ("mice1", "mice2"):
            key = f"f{fold}_{mouse}"
            z = np.load(PIN1_DIR / "slots" / key / "paired_scores.npz")
            cells[key] = {
                "yt_sha": sha_arr(z["yt"]),
                "o_cand_sha": sha_arr(z["o_cand"]),
                "o_pin0_sha": sha_arr(z["o_pin0"]),
                "o_cand_mean": float(z["o_cand"].mean()),
                "o_pin0_mean": float(z["o_pin0"].mean()),
                "delta": float(z["o_cand"].mean() - z["o_pin0"].mean()),
                "n": int(len(z["yt"])),
                "n_unique_yt": int(len(np.unique(z["yt"]))),
            }
    out["archived_cells"] = cells
    # Exp23 copied arrays byte match
    e23 = np.load(ROOT / "runs/exp23_t2_session_shift_aug/slots/f0_mice2/paired_scores.npz")
    a = np.load(PIN1_DIR / "slots/f0_mice2/paired_scores.npz")
    out["exp23_f0_mice2_byte_match"] = {
        "yt": bool(np.array_equal(e23["yt"], a["yt"]) and sha_arr(e23["yt"]) == sha_arr(a["yt"])),
        "o_arch_vs_o_cand": bool(np.array_equal(e23["o_arch"], a["o_cand"])),
        "o_pin0": bool(np.array_equal(e23["o_pin0"], a["o_pin0"])),
    }
    # Validation ordered IDs + member trial IDs
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    proto = build_fold_protocol(root, fold=0)
    items = [it for it in proto["val_s2"] if it["mouse"] == "mice2"]
    assert len(items) == N_S2
    yt = np.array([int(it["target"]) for it in items], np.int64)
    assert np.array_equal(yt, a["yt"]), "current protocol yt ≠ archived yt order"
    # member identity hash
    member_rows = []
    for it in items:
        mems = tuple(sorted((m.block_key, int(m.sample_index)) for m in it["members"]))
        member_rows.append((int(it["target"]), mems))
    out["f0_mice2_val"] = {
        "n": len(items),
        "yt_sha": sha_arr(yt),
        "member_structure_sha": sha_bytes(repr(member_rows).encode()),
        "fit_n": sum(1 for it in proto["train_fit"] if it["mouse"] == "mice2"),
        "split_counts": {
            "s1": sum(1 for it in proto["val_s1"] if it["mouse"] == "mice2"),
            "s2": N_S2,
            "s3": sum(1 for it in proto["val_s3"] if it["mouse"] == "mice2"),
        },
    }
    assert out["f0_mice2_val"]["split_counts"] == {"s1": N_S1, "s2": N_S2, "s3": N_S3}

    # Glyph bank hash
    pics = load_pictures(root)
    bin_pics = binarize_glyphs(pics)
    out["glyph_bank"] = {
        "shape": list(bin_pics.shape),
        "sha256": sha_arr(bin_pics),
        "pics_raw_sha256": sha_arr(pics),
    }

    # S: Exp23 pinned vs current load_S
    memo_path = ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz"
    if not memo_path.exists():
        memo_path = CACHE / "exact_pair_ocf_memo.npz"
    memo = ExactPairOCFMemo(memo_path)
    S_now = load_S(memo)
    out["S_now_sha"] = sha_arr(S_now)
    out["hybrid_sha"] = sha_bytes(HYBRID.read_bytes()) if HYBRID.exists() else None
    out["memo_path"] = str(memo_path)
    out["memo_mtime"] = memo_path.stat().st_mtime if memo_path.exists() else None
    if EXP23_S.exists():
        zS = np.load(EXP23_S)
        S23 = zS["S"]
        out["S_exp23_sha"] = sha_arr(S23)
        out["S_exp23_vs_now_equal"] = bool(np.array_equal(S23, S_now))
        out["S_exp23_max_abs_diff"] = float(np.max(np.abs(S23.astype(np.float64) - S_now.astype(np.float64))))
    else:
        out["S_exp23_sha"] = None

    # Rescore Exp23 pred_replay with current scorer + local memo
    if "pred_replay" in e23.files:
        memo_eval = ExactPairOCFMemo(OUT / "stageA_eval_memo.npz")
        o_rescored = eval_ocf_closed_bank(
            e23["pred_replay"].astype(np.int64), e23["yt"].astype(np.int64), bin_pics, memo_eval, n_workers=1
        ).astype(np.float64)
        memo_eval.save()
        out["rescore_pred_replay"] = {
            "saved_o_replay_mean": float(e23["o_replay"].mean()),
            "rescored_mean": float(o_rescored.mean()),
            "max_abs_row_diff": float(np.max(np.abs(o_rescored - e23["o_replay"]))),
            "mean_abs_row_diff": float(np.mean(np.abs(o_rescored - e23["o_replay"]))),
            "n_diff_rows": int(np.sum(np.abs(o_rescored - e23["o_replay"]) > 1e-9)),
        }
    return out


def assemble_base_logits_manual(pb, items, device):
    """Exp23-style manual RG/CZ/LDA blend (should match logits_for)."""
    Xr = np.stack([pool(pb["rg"], it, huber=True) for it in items]).astype(np.float32)
    Zw = embed_whitened(pb["st"], Xr)
    Xc = np.stack([pool(pb["cz"], it, huber=True) for it in items]).astype(np.float32)
    L_rg = adapter_logits(pb["model_rg"], Zw, pb["p_rg"], device)
    L_cz = adapter_logits(pb["model_cz"], embed_whitened(pb["st_cz"], Xc), pb["p_cz"], device)
    L_lda = Zw @ pb["st"]["centroids_n"].T
    return blend([L_rg, L_cz, L_lda], W_3VIEW), dict(L_rg=L_rg, L_cz=L_cz, L_lda=L_lda, Zw=Zw)


def stage_b_rebuild(cells: list[tuple[int, str]], device: torch.device) -> dict:
    """Codex step 2/3: rebuild packs once; shared Zi → both decoders."""
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    # Immutable S snapshot for this diagnostic run
    memo_src = ExactPairOCFMemo(
        (ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz")
        if (ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz").exists()
        else CACHE / "exact_pair_ocf_memo.npz"
    )
    S = load_S(memo_src).copy()
    S_sha = sha_arr(S)
    pin = OUT / "S_diag_pinned.npz"
    if not pin.exists():
        np.savez_compressed(pin, S=S, sha256=np.array(S_sha))
    else:
        old = np.load(pin)
        if sha_arr(old["S"]) != S_sha:
            log(f"WARN S changed vs prior diag pin: {sha_arr(old['S'])[:12]} vs {S_sha[:12]}")
        S = old["S"]
        S_sha = sha_arr(S)
    memo_eval = ExactPairOCFMemo(OUT / "stageB_eval_memo.npz")
    targets = np.asarray(contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))[0], np.float32)

    rows = []
    for fold, mouse in cells:
        key = f"f{fold}_{mouse}"
        log(f"=== rebuild {key} device={device} ===")
        proto = build_fold_protocol(root, fold=fold)
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        yt = np.array([int(it["target"]) for it in items], np.int64)
        arch = np.load(PIN1_DIR / "slots" / key / "paired_scores.npz")
        assert np.array_equal(yt, arch["yt"])

        base_raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
        rc5_raw = {k: load_rc5(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
        pb = build_view_pack(base_raw, fit, targets, device)
        pr = build_view_pack(rc5_raw, fit, targets, device)

        L_can = logits_for(pb, items, device)
        L_man, parts = assemble_base_logits_manual(pb, items, device)
        L_rc5 = logits_for(pr, items, device)
        path_diff = {
            "base_logits_max_abs": float(np.max(np.abs(L_can - L_man))),
            "base_logits_equal": bool(np.allclose(L_can, L_man, rtol=0, atol=0)),
        }
        Zi = (1.0 - ALPHA) * prepare_Zi(L_can) + ALPHA * prepare_Zi(L_rc5)
        Zi_man = (1.0 - ALPHA) * prepare_Zi(L_man) + ALPHA * prepare_Zi(L_rc5)
        path_diff["Zi_max_abs"] = float(np.max(np.abs(Zi - Zi_man)))

        classes = pb["classes"]
        # Dual entry points for candidate decoder (should match)
        pred_c1 = decode_cand(Zi, classes, S)
        P = sinkhorn(Zi, 0.5)
        pred_c2, *_ = mbr_from_support(P, classes, S, P)
        pred_p = decode_pin0(Zi, classes, S)
        assert np.array_equal(pred_c1, pred_c2), "candidate decoder entry points disagree"

        o_c = eval_ocf_closed_bank(pred_c1, yt, bin_pics, memo_eval, n_workers=1).astype(np.float64)
        o_p = eval_ocf_closed_bank(pred_p, yt, bin_pics, memo_eval, n_workers=1).astype(np.float64)
        z = paired_sample_bootstrap_z(o_c, o_p, n_boot=500, seed=SEED + fold * 23)

        slot = OUT / "slots" / key
        slot.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            slot / "rebuild.npz",
            yt=yt,
            Zi=Zi.astype(np.float32),
            pred_pin1=pred_c1,
            pred_pin0=pred_p,
            o_pin1=o_c,
            o_pin0=o_p,
            o_arch_pin1=arch["o_cand"],
            o_arch_pin0=arch["o_pin0"],
            classes=classes,
        )
        row = {
            "fold": fold,
            "mouse": mouse,
            "arch_pin1": float(arch["o_cand"].mean()),
            "arch_pin0": float(arch["o_pin0"].mean()),
            "arch_delta": float(arch["o_cand"].mean() - arch["o_pin0"].mean()),
            "rebuilt_pin1": float(o_c.mean()),
            "rebuilt_pin0": float(o_p.mean()),
            "rebuilt_delta": float(o_c.mean() - o_p.mean()),
            "abs_gap_pin1_vs_arch": float(o_c.mean() - arch["o_cand"].mean()),
            "abs_gap_pin0_vs_arch": float(o_p.mean() - arch["o_pin0"].mean()),
            "z_rebuilt_delta": float(z["z"]),
            "ci95": z["ci95"],
            "pred_changed_frac": float((pred_c1 != pred_p).mean()),
            "path_diff": path_diff,
            "n": N_S2,
        }
        log(
            f"  arch PIN1/PIN0={row['arch_pin1']:.3f}/{row['arch_pin0']:.3f} Δ={row['arch_delta']:+.3f} | "
            f"rebuild={row['rebuilt_pin1']:.3f}/{row['rebuilt_pin0']:.3f} Δ={row['rebuilt_delta']:+.3f} | "
            f"abs_gap_PIN1={row['abs_gap_pin1_vs_arch']:+.3f}"
        )
        rows.append(row)
        memo_eval.save()

    result = {
        "stage": "B_rebuild",
        "device": str(device),
        "S_sha": S_sha,
        "rows": rows,
        "pin0_package_sha": PIN0_SHA,
    }
    if len(rows) == 4:
        delta = float(np.mean([r["rebuilt_delta"] for r in rows]))
        o_c = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "rebuild.npz")["o_pin1"] for r in rows])
        o_p = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "rebuild.npz")["o_pin0"] for r in rows])
        z = paired_sample_bootstrap_z(o_c, o_p, n_boot=500, seed=3)
        per_fold = {f: float(np.mean([r["rebuilt_delta"] for r in rows if r["fold"] == f])) for f in (0, 1)}
        mouse_d = {m: float(np.mean([r["rebuilt_delta"] for r in rows if r["mouse"] == m])) for m in ("mice1", "mice2")}
        gates = {
            "delta_T2_ge_0.30": delta >= 0.30,
            "em_ge_0.10": (delta / 3) >= 0.10,
            "z_ge_2.5": z["z"] >= 2.5,
            "per_fold_positive": all(v > 0 for v in per_fold.values()),
            "no_mouse_regression": all(v >= 0 for v in mouse_d.values()),
            "each_cell_nonneg": all(r["rebuilt_delta"] >= 0 for r in rows),
        }
        result.update(
            {
                "pooled_delta": delta,
                "pooled_z": float(z["z"]),
                "per_fold_delta": per_fold,
                "mouse_delta": mouse_d,
                "gates": gates,
                "gates_pass": all(gates.values()),
            }
        )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("A", "B", "AB", "full"), default="AB")
    args = ap.parse_args()
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log(f"PIN1 repro diagnostics stage={args.stage}")

    report = {"pin0_sha": PIN0_SHA, "allow_kaggle_submit": False}
    if args.stage in ("A", "AB", "full"):
        A = stage_a_identities()
        report["A"] = A
        (OUT / "stageA.json").write_text(json.dumps(A, indent=2, default=float))
        log(f"Stage A done. S_now vs Exp23 equal={A.get('S_exp23_vs_now_equal')} rescore={A.get('rescore_pred_replay')}")

    if args.stage in ("B", "AB", "full"):
        device = torch.device("cpu")  # match archive device
        cells = [(0, "mice2")]
        if args.stage == "full":
            cells = [(0, "mice2"), (0, "mice1"), (1, "mice1"), (1, "mice2")]
        B = stage_b_rebuild(cells, device)
        report["B"] = B
        (OUT / "stageB.json").write_text(json.dumps(B, indent=2, default=float))
        # Auto-expand if F0 mice2 rebuilt delta supports pin
        if args.stage == "AB" and B["rows"]:
            r0 = B["rows"][0]
            # Codex: positive F0 mice2 rebuilt Δ → expand remaining cells; reuse diagnostic cell
            if r0["rebuilt_delta"] > 0:
                log("F0 mice2 rebuilt Δ>0 → expanding remaining 3 cells (reuse f0_mice2)")
                B_rest = stage_b_rebuild([(0, "mice1"), (1, "mice1"), (1, "mice2")], device)
                rows4 = B["rows"] + B_rest["rows"]
                o_c = np.concatenate(
                    [np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "rebuild.npz")["o_pin1"] for r in rows4]
                )
                o_p = np.concatenate(
                    [np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "rebuild.npz")["o_pin0"] for r in rows4]
                )
                z = paired_sample_bootstrap_z(o_c, o_p, n_boot=500, seed=3)
                delta = float(np.mean([r["rebuilt_delta"] for r in rows4]))
                per_fold = {f: float(np.mean([r["rebuilt_delta"] for r in rows4 if r["fold"] == f])) for f in (0, 1)}
                mouse_d = {
                    m: float(np.mean([r["rebuilt_delta"] for r in rows4 if r["mouse"] == m])) for m in ("mice1", "mice2")
                }
                gates = {
                    "delta_T2_ge_0.30": delta >= 0.30,
                    "em_ge_0.10": (delta / 3) >= 0.10,
                    "z_ge_2.5": z["z"] >= 2.5,
                    "per_fold_positive": all(v > 0 for v in per_fold.values()),
                    "no_mouse_regression": all(v >= 0 for v in mouse_d.values()),
                    "each_cell_nonneg": all(r["rebuilt_delta"] >= 0 for r in rows4),
                }
                B4 = {
                    "stage": "B_four_cell",
                    "device": str(device),
                    "S_sha": B["S_sha"],
                    "rows": rows4,
                    "pooled_delta": delta,
                    "pooled_z": float(z["z"]),
                    "per_fold_delta": per_fold,
                    "mouse_delta": mouse_d,
                    "gates": gates,
                    "gates_pass": all(gates.values()),
                }
                report["B_four_cell"] = B4
                (OUT / "stageB_four_cell.json").write_text(json.dumps(B4, indent=2, default=float))
                log(
                    f"4-cell rebuilt ΔT2={delta:+.4f} z={z['z']:.3f} gates_pass={all(gates.values())}"
                )

    report["elapsed_s"] = time.perf_counter() - t0
    (OUT / "diag_report.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({k: report[k] for k in report if k not in ("A", "B", "B_four_cell")}, indent=2))
    if "A" in report:
        print("A_keys", list(report["A"].keys()))
    if "B" in report:
        print(json.dumps(report["B"]["rows"], indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
