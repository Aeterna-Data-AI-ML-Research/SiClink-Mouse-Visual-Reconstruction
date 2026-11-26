#!/usr/bin/env python3
"""Patched OCF-soft CE gate — sparse Top-K Q + expected-OCF loss.

Corrections vs v1:
1. Sparse Top-K=24 Q, T_soft=5, self-mass assert [0.55,0.72], zero tail
2. loss = 0.5 soft_ce + 0.5 eOCF + 0.15 cos (same seed/bs/features as base)
3. row_z(logits) BEFORE CSLS+MBR on both arms; log argmax / MBR / Top20-neigh OCF
4. Train once per (mouse, fold); score all 6 slots (S1/S2/S3 × mice1/2)
5. Fold-0 early-kill on Δ_OCF_MBR >= +0.10 (not Top-20 ID recall)

ALLOW_KAGGLE_SUBMIT=False. Cloud $0. Full-fold n.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    FULL_FOLD="1",
    PYTHONUNBUFFERED="1",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import (  # noqa: E402
    adapter_logits,
    train_residual_adapter,
    train_residual_adapter_ocf_soft,
)
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore  # noqa: E402
from siclink.paired_gate import slot_gate  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "ocf_soft_ce"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
CHAMP_EM = 21.074994391377768
EPOCHS = 6
SEED = 0
T_SOFT = 5.0
K_SPARSE = 24
TAU_TRAIN = 0.5
FOLD0_MIN_DELTA = 0.10
MICE = ("mice1", "mice2")
TASKS = ("S1", "S2", "S3")


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G: int) -> np.ndarray:
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_logits(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """row_z FIRST, then CSLS — same path for base and cand."""
    Zi0 = row_zscore(logits)
    hub = Zi0.mean(axis=0)
    Zi = csls_debias(Zi0, beta=BETA, hub_means=hub)
    return Zi, hub


def mean_top20_neighbor_ocf(Zi: np.ndarray, classes: np.ndarray, yt: np.ndarray, S: np.ndarray) -> float:
    """Mean bank-S of Top-20 logit neighbors vs true glyph (0–100)."""
    classes = np.asarray(classes, np.int64)
    kk = min(20, Zi.shape[1])
    top = np.argpartition(-Zi, kk - 1, axis=1)[:, :kk]
    vals = []
    for i, y in enumerate(yt):
        neigh = classes[top[i]]
        vals.append(float(S[neigh, int(y)].mean()))
    return float(np.mean(vals)) if vals else float("nan")


def score_arm(logits, classes, yt, S, bin_pics, memo) -> dict:
    Zi, _ = prepare_logits(logits)
    # Top-1 argmax on the same calibrated Zi used for MBR
    pred_arg = classes[np.argmax(Zi, axis=1)]
    ocf_arg = eval_ocf_closed_bank(pred_arg, yt, bin_pics, memo, n_workers=8)
    pred_mbr = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf_mbr = eval_ocf_closed_bank(pred_mbr, yt, bin_pics, memo, n_workers=8)
    neigh20 = mean_top20_neighbor_ocf(Zi, classes, yt, S)
    return {
        "ocf_mbr": ocf_mbr,
        "ocf_argmax": ocf_arg,
        "ocf_mbr_mean": float(ocf_mbr.mean()),
        "ocf_argmax_mean": float(ocf_arg.mean()),
        "mean_top20_neighbor_ocf": float(neigh20),
        "n": int(len(yt)),
    }


def train_mouse_fold(device, root, bin_pics, S, memo, targets, mouse: str, fold: int) -> dict:
    """One base + one cand adapter; score Val-S1/S2/S3 for this mouse."""
    log(f"TRAIN {mouse} fold{fold}…")
    proto = build_fold_protocol(root, fold=fold, seed=0)
    rg = {}
    for key, block in proto["blocks"].items():
        if key.startswith(mouse + "/"):
            rg[key] = rank_gauss_block(load_raw(key, block))
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    Xrg, y, _ = explode(rg, fit)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    Zw = embed_whitened(st, Xrg)

    # Identical seed → same init + shuffle; ONLY loss differs
    model_b, classes, p_b = train_residual_adapter(
        Zw, y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_c, classes_c, p_c, q_meta = train_residual_adapter_ocf_soft(
        Zw,
        y,
        targets,
        S,
        device=device,
        epochs=EPOCHS,
        seed=SEED,
        T_soft=T_SOFT,
        K=K_SPARSE,
        tau_train=TAU_TRAIN,
    )
    assert np.array_equal(classes, classes_c)
    log(
        f"  Q self_mass={q_meta['self_mass_mean']:.4f} "
        f"tail={q_meta['tail_mass']:.1e} C={q_meta['C']}"
    )

    val_map = {"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}
    task_scores = {}
    for task in TASKS:
        items = [it for it in proto[val_map[task]] if it["mouse"] == mouse]
        assert len(items) == EXPECTED[task], (mouse, fold, task, len(items))
        Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
        yt = np.array([int(it["target"]) for it in items], np.int64)
        Zq = embed_whitened(st, Xr)
        L_b = adapter_logits(model_b, Zq, p_b, device)
        L_c = adapter_logits(model_c, Zq, p_c, device)
        sc_b = score_arm(L_b, classes, yt, S, bin_pics, memo)
        sc_c = score_arm(L_c, classes, yt, S, bin_pics, memo)
        d = sc_c["ocf_mbr_mean"] - sc_b["ocf_mbr_mean"]
        task_scores[task] = {
            "base": sc_b,
            "cand": sc_c,
            "delta_mbr": float(d),
            "delta_argmax": float(sc_c["ocf_argmax_mean"] - sc_b["ocf_argmax_mean"]),
            "delta_neigh20": float(
                sc_c["mean_top20_neighbor_ocf"] - sc_b["mean_top20_neighbor_ocf"]
            ),
        }
        log(
            f"  {mouse}/{task} fold{fold} "
            f"MBR {sc_b['ocf_mbr_mean']:.3f}→{sc_c['ocf_mbr_mean']:.3f} Δ={d:+.3f} | "
            f"Argmax {sc_b['ocf_argmax_mean']:.3f}→{sc_c['ocf_argmax_mean']:.3f} | "
            f"Neigh20 {sc_b['mean_top20_neighbor_ocf']:.2f}→{sc_c['mean_top20_neighbor_ocf']:.2f}"
        )
    return {"q_meta": q_meta, "tasks": task_scores}


def run_all(device, bin_pics, S, memo, targets) -> dict:
    log("=== PATCHED soft-CE: 2 mice × 2 folds → 6 slots ===")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    # Fold-0 for both mice
    fold0 = {}
    for mouse in MICE:
        fold0[mouse] = train_mouse_fold(
            device, root, bin_pics, S, memo, targets, mouse, fold=0
        )

    # Early-kill per slot on Fold-0 Δ_MBR
    pass_fold1_mice = set()
    early = {}
    for mouse in MICE:
        for task in TASKS:
            key = f"{task}/{mouse}"
            d0 = fold0[mouse]["tasks"][task]["delta_mbr"]
            if d0 >= FOLD0_MIN_DELTA:
                early[key] = "PASS"
                pass_fold1_mice.add(mouse)
                log(f"FOLD0 {key} PASS Δ={d0:+.3f} ≥ +{FOLD0_MIN_DELTA}")
            else:
                early[key] = "KILL"
                log(f"FOLD0 {key} KILL Δ={d0:+.3f} < +{FOLD0_MIN_DELTA}")

    fold1 = {}
    for mouse in sorted(pass_fold1_mice):
        fold1[mouse] = train_mouse_fold(
            device, root, bin_pics, S, memo, targets, mouse, fold=1
        )

    # Slot gates
    slots = {}
    kept = []
    for mouse in MICE:
        for task in TASKS:
            key = f"{task}/{mouse}"
            t0 = fold0[mouse]["tasks"][task]
            if early[key] == "KILL":
                slots[key] = {
                    "verdict": "KILL",
                    "reason": "fold0_delta_lt_0.10",
                    "delta_fold0": t0["delta_mbr"],
                    "fold0": {
                        "ocf_base_mbr": t0["base"]["ocf_mbr_mean"],
                        "ocf_cand_mbr": t0["cand"]["ocf_mbr_mean"],
                        "ocf_base_argmax": t0["base"]["ocf_argmax_mean"],
                        "ocf_cand_argmax": t0["cand"]["ocf_argmax_mean"],
                        "neigh20_base": t0["base"]["mean_top20_neighbor_ocf"],
                        "neigh20_cand": t0["cand"]["mean_top20_neighbor_ocf"],
                        "n": t0["base"]["n"],
                    },
                }
                log(f"GATE {key} KILL (fold0)")
                continue
            if mouse not in fold1:
                slots[key] = {
                    "verdict": "KILL",
                    "reason": "fold1_missing",
                    "delta_fold0": t0["delta_mbr"],
                }
                continue
            t1 = fold1[mouse]["tasks"][task]
            gate = slot_gate(
                ocf_cand_fold0=t0["cand"]["ocf_mbr"],
                ocf_base_fold0=t0["base"]["ocf_mbr"],
                ocf_cand_fold1=t1["cand"]["ocf_mbr"],
                ocf_base_fold1=t1["base"]["ocf_mbr"],
                min_delta=0.20,
                min_z=2.5,
            )
            gate["verdict"] = "KEEP" if gate["keep"] else "KILL"
            gate["metrics"] = {
                "f0_argmax_d": t0["delta_argmax"],
                "f1_argmax_d": t1["delta_argmax"],
                "f0_neigh20_d": t0["delta_neigh20"],
                "f1_neigh20_d": t1["delta_neigh20"],
                "f0_mbr_base": t0["base"]["ocf_mbr_mean"],
                "f0_mbr_cand": t0["cand"]["ocf_mbr_mean"],
                "f1_mbr_base": t1["base"]["ocf_mbr_mean"],
                "f1_mbr_cand": t1["cand"]["ocf_mbr_mean"],
            }
            slots[key] = gate
            if gate["keep"]:
                kept.append(key)
            log(
                f"GATE {key} {gate['verdict']} "
                f"Δ={gate['delta_mean']:+.4f} z={gate['paired_z']:.3f}"
            )

    out = {
        "slots": slots,
        "kept": kept,
        "early_fold0": early,
        "T_soft": T_SOFT,
        "K": K_SPARSE,
        "tau_train": TAU_TRAIN,
        "epochs": EPOCHS,
        "seed": SEED,
        "q_meta_fold0": {m: fold0[m]["q_meta"] for m in MICE},
    }
    (OUT / "gates.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def promote_decision(gates: dict) -> dict:
    log("=== D: promote / package (EM Δ≥+0.30, z≥2.5) ===")
    kept = gates.get("kept") or []
    # Task equal-mean: per task average of mice slot deltas (missing=0), then mean of 3 tasks
    task_d = {}
    for task in TASKS:
        ds = []
        for mouse in MICE:
            key = f"{task}/{mouse}"
            g = gates["slots"].get(key) or {}
            if g.get("verdict") == "KEEP":
                ds.append(float(g["delta_mean"]))
            else:
                ds.append(0.0)
        task_d[task] = float(np.mean(ds))
    em_delta = float(np.mean([task_d[t] for t in TASKS]))
    zs = [float(gates["slots"][k]["paired_z"]) for k in kept]
    package_eligible = bool(
        kept and em_delta >= 0.30 and (all(z >= 2.5 for z in zs) if zs else False)
    )
    out = {
        "kept": kept,
        "task_delta": task_d,
        "em_delta_est": em_delta,
        "package_eligible": package_eligible,
        "promote": package_eligible,
        "allow_kaggle_submit": False,
        "champion_em": CHAMP_EM,
        "public_lb_floor": 22.63617,
        "note": "no_package" if not package_eligible else "eligible_but_submit_locked",
    }
    (OUT / "promote.json").write_text(json.dumps(out, indent=2))
    log(
        f"D promote={out['promote']} EMΔ={em_delta:+.4f} "
        f"tasks={ {k: round(v, 4) for k, v in task_d.items()} } "
        f"n_kept={len(kept)} SUBMIT_LOCKED"
    )
    return out


def main() -> int:
    t0 = time.perf_counter()
    (OUT / "run.log").write_text("")
    log(f"OCF-soft CE PATCHED start ALLOW_KAGGLE_SUBMIT={ALLOW_KAGGLE_SUBMIT}")
    device = pick_device()
    log(f"device={device} T_soft={T_SOFT} K={K_SPARSE} tau_train={TAU_TRAIN} seed={SEED}")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    # Smoke-assert Q builder on full bank classes subset
    from siclink.exp03_model import build_sparse_topk_Q

    probe_c = np.arange(min(512, len(bin_pics)), dtype=np.int64)
    _, _, qmeta = build_sparse_topk_Q(S, probe_c, K=K_SPARSE, T_soft=T_SOFT)
    log(f"Q probe self_mass={qmeta['self_mass_mean']:.4f} (assert ok)")

    gates = run_all(device, bin_pics, S, memo, targets)
    promo = promote_decision(gates)
    summary = {
        "gates": gates,
        "promote": promo,
        "elapsed_sec": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
        "patch": "sparse_topk_eocf_v2",
    }
    memo.save()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    board = {
        "kept": gates.get("kept"),
        "promote": promo.get("promote"),
        "em_delta_est": promo.get("em_delta_est"),
        "slots": {k: v.get("verdict") for k, v in gates.get("slots", {}).items()},
    }
    log(f"DONE elapsed={summary['elapsed_sec']:.0f}s")
    print(json.dumps(board, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
