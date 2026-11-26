#!/usr/bin/env python3
"""Unattended Forward-encoder + open-set climber (path to 35–40+).

War-room #1: p(spikes|I) Mahalanobis LL fused with exp03 retrieval.
Then open-set S1 via STA spatial bank (H8) ⊕ forward LL over train bank.

Mac MPS only. ALLOW_KAGGLE_SUBMIT=False. Full-fold n.
Gates vs champion abs floors + paired twin when applicable.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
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
import torch

from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    blend,
    exact_mbr,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.autoresearch.heads_v2 import h6_v2_logits, h8_v2_spatial_logits  # noqa: E402
from siclink.exp03_model import adapter_logits, train_residual_adapter  # noqa: E402
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_approx import zscore_logits  # noqa: E402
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

OUT = ROOT / "runs" / "forward_openset_climber"
OUT.mkdir(parents=True, exist_ok=True)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
TAU, BETA, TOP_M = 0.75, 0.25, 32
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
CHAMP = {
    "S1": 20.14544916152954,
    "S2": 24.21658945083618,
    "S3/mice1": 19.807289123535156,
    "S3/mice2": 17.9186,
}
CHAMP_EM = 21.074994391377768
SEED = 0
EPOCHS_ADAPTER = 8
EPOCHS_FWD = 12  # short MPS-friendly; h6_v2 uses steps=epochs*80


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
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


def prepare_Zi(logits: np.ndarray) -> np.ndarray:
    Zi0 = row_zscore(logits)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def score_mbr(logits, classes, yt, S, bin_pics, memo, *, n_workers: int = 1):
    """n_workers=1: S3 full-fold kept OOMing overnight at 8 and at 2."""
    Zi = prepare_Zi(logits)
    pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=n_workers)
    return ocf, float(ocf.mean()), pred


def ckpt_path(fold: int, mouse: str, task: str) -> Path:
    return OUT / "ckpt" / f"f{fold}_{mouse}_{task}.npz"


def save_task_ckpt(fold, mouse, task, sc: dict) -> None:
    d = OUT / "ckpt"
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "ocf": np.asarray(sc["ocf"], np.float32),
        "base_ocf": np.asarray(sc["base_ocf"], np.float32),
        "L": np.asarray(sc["L"], np.float32),
        "mean": np.float32(sc["mean"]),
        "base_mean": np.float32(sc["base_mean"]),
        "rec": np.float32(sc.get("rec", 0)),
        "base_rec": np.float32(sc.get("base_rec", 0)),
        "used_fuse": np.int8(1 if sc.get("used_fuse") else 0),
        "used_h8": np.int8(1 if sc.get("used_h8") else 0),
    }
    if "yt" in sc:
        payload["yt"] = np.asarray(sc["yt"], np.int64)
    if "classes" in sc:
        payload["classes"] = np.asarray(sc["classes"], np.int64)
    if "ocf_exact" in sc:
        payload["ocf_exact"] = np.asarray(sc["ocf_exact"], np.float32)
        payload["mean_exact"] = np.float32(sc["mean_exact"])
    np.savez_compressed(ckpt_path(fold, mouse, task), **payload)
    meta = {k: sc[k] for k in ("w", "w_h8", "open_set") if k in sc}
    (d / f"f{fold}_{mouse}_{task}.json").write_text(json.dumps(meta, indent=2, default=float))


def load_task_ckpt(fold, mouse, task) -> dict | None:
    p = ckpt_path(fold, mouse, task)
    if not p.exists():
        return None
    z = np.load(p)
    meta_p = OUT / "ckpt" / f"f{fold}_{mouse}_{task}.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    out = {
        "ocf": z["ocf"],
        "base_ocf": z["base_ocf"],
        "L": z["L"],
        "mean": float(z["mean"]),
        "base_mean": float(z["base_mean"]),
        "rec": float(z["rec"]),
        "base_rec": float(z["base_rec"]),
        "used_fuse": bool(int(z["used_fuse"])),
        "used_h8": bool(int(z["used_h8"])),
        "w": meta.get("w"),
        "open_set": meta.get("open_set", False),
    }
    if "yt" in z.files:
        out["yt"] = z["yt"]
    if "classes" in z.files:
        out["classes"] = z["classes"]
    if "ocf_exact" in z.files:
        out["ocf_exact"] = z["ocf_exact"]
        out["mean_exact"] = float(z["mean_exact"])
    return out


def score_exact_mbr(logits, classes, yt, S, bin_pics, memo, *, n_workers: int = 1):
    Zi = prepare_Zi(logits)
    pred = exact_mbr(Zi, classes, S, memo, tau=TAU, top_m=TOP_M, K=64)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=n_workers)
    return ocf, float(ocf.mean()), pred


def _release_mem() -> None:
    import gc

    gc.collect()
    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def topk_recall(logits, classes, yt, k=20) -> float:
    classes = np.asarray(classes, np.int64)
    c2i = {int(c): i for i, c in enumerate(classes)}
    kk = min(k, logits.shape[1])
    top = np.argpartition(-logits, kk - 1, axis=1)[:, :kk]
    hit = sum(
        1
        for i, y in enumerate(yt)
        if (yi := c2i.get(int(y))) is not None and yi in set(top[i].tolist())
    )
    return hit / max(len(yt), 1)


def fuse_safe(
    L_base,
    L_fwd,
    classes,
    yt,
    S,
    bin_pics,
    memo,
    weights=(0.85, 0.70, 0.55),
    *,
    n_workers: int = 1,
):
    """Pick fuse weight that maximizes MBR OCF without Top-20 collapse vs base."""
    ocf_b, mean_b, _ = score_mbr(
        L_base, classes, yt, S, bin_pics, memo, n_workers=n_workers
    )
    rec_b = topk_recall(L_base, classes, yt, 20)
    best = {
        "ocf": ocf_b,
        "mean": mean_b,
        "rec": rec_b,
        "w": 1.0,
        "used_fuse": False,
        "L": L_base,
    }
    Zb = zscore_logits(L_base)
    Zf = zscore_logits(L_fwd)
    for w in weights:
        L = w * Zb + (1.0 - w) * Zf
        ocf, mean, _ = score_mbr(
            L, classes, yt, S, bin_pics, memo, n_workers=n_workers
        )
        rec = topk_recall(L, classes, yt, 20)
        # safety: do not drop Top-20 more than 1pp; require OCF lift
        if mean > best["mean"] and rec >= rec_b - 0.01:
            best = {
                "ocf": ocf,
                "mean": mean,
                "rec": rec,
                "w": float(w),
                "used_fuse": True,
                "L": L,
            }
        _release_mem()
    best["base_mean"] = mean_b
    best["base_rec"] = rec_b
    best["base_ocf"] = ocf_b
    return best


def build_rg(proto, mouse):
    rg = {}
    for key, block in proto["blocks"].items():
        if key.startswith(mouse + "/"):
            rg[key] = rank_gauss_block(load_raw(key, block))
    return rg


def train_fold_models(device, proto, rg, targets, bin_pics, mouse, epochs_fwd):
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    Xrg, y, sess = explode(rg, fit)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    Zw = embed_whitened(st, Xrg)
    model, classes, pmap = train_residual_adapter(
        Zw, y, targets, device=device, epochs=EPOCHS_ADAPTER, seed=SEED
    )
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert nparam >= 300_000, nparam
    return {
        "st": st,
        "model": model,
        "classes": classes,
        "pmap": pmap,
        "Zw": Zw,
        "y": y,
        "sess": sess,
        "nparam": nparam,
        "Xrg": Xrg,
    }


def fwd_logits_for(pack, Xq, sess_q, bin_pics, device, epochs_fwd):
    # Column-std after LL (CV≡test style)
    L = h6_v2_logits(
        X_train=pack["Zw"],
        y_train=pack["y"],
        sess_train=pack["sess"],
        X_query=Xq,
        sess_query=sess_q,
        bin_pics=bin_pics,
        classes=pack["classes"],
        device=device,
        epochs=epochs_fwd,
    )
    L = (L - L.mean(0, keepdims=True)) / (L.std(0, keepdims=True) + 1e-5)
    return L


def eval_task(device, proto, rg, pack, targets, S, bin_pics, memo, mouse, task, epochs_fwd):
    val_key = {"S1": "val_s1", "S2": "val_s2", "S3": "val_s3"}[task]
    items = [it for it in proto[val_key] if it["mouse"] == mouse]
    assert len(items) == EXPECTED[task], (mouse, task, len(items))
    Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
    yt = np.array([int(it["target"]) for it in items], np.int64)
    sess_q = [it["members"][0].block_key.split("/")[-1] for it in items]
    Zq = embed_whitened(pack["st"], Xr)
    log(f"  {mouse}/{task} adapter logits n={len(yt)}…")
    L_exp = adapter_logits(pack["model"], Zq, pack["pmap"], device)
    _release_mem()

    if task == "S3":
        # Survival path: macOS silently SIGKILLs during H6 MPS+fuse on S3 (7224).
        # mice1/S3 already showed fuseΔ≈0; score exp03 base only, keep L for F3 Exact-MBR.
        log(f"  {mouse}/{task} S3_BASE_ONLY (skip H6 fuse — anti-SIGKILL) soft_mbr…")
        ocf_b, mean_b, _ = score_mbr(
            L_exp, pack["classes"], yt, S, bin_pics, memo, n_workers=1
        )
        log(f"  {mouse}/{task} S3_BASE_ONLY mean={mean_b:.3f}")
        return {
            "ocf": ocf_b,
            "mean": mean_b,
            "rec": topk_recall(L_exp, pack["classes"], yt, 20),
            "base_rec": topk_recall(L_exp, pack["classes"], yt, 20),
            "base_mean": mean_b,
            "base_ocf": ocf_b,
            "w": 1.0,
            "used_fuse": False,
            "used_h8": False,
            "L": L_exp,
            "yt": yt,
            "classes": pack["classes"],
            "open_set": False,
            "s3_base_only": True,
        }

    # S1/S2: H6 on CPU for S2 to cut MPS pressure (S1 stays device for H8 blend).
    fwd_dev = torch.device("cpu") if task == "S2" else device
    log(f"  {mouse}/{task} H6 forward on {fwd_dev}…")
    L_fwd = fwd_logits_for(pack, Zq, sess_q, bin_pics, fwd_dev, epochs_fwd)
    _release_mem()

    if task == "S1":
        # H8 STA bank-retrieval first (attribution baseline before manifold decoder).
        log(f"  {mouse}/{task} H8 STA + fuse search…")
        L_h8 = h8_v2_spatial_logits(
            X_train=pack["Zw"],
            y_train=pack["y"],
            X_query=Zq,
            bin_pics=bin_pics,
            classes=pack["classes"],
        )
        ocf_b, mean_b, _ = score_mbr(L_exp, pack["classes"], yt, S, bin_pics, memo)
        best = {
            "ocf": ocf_b,
            "mean": mean_b,
            "rec": 0.0,
            "base_rec": 0.0,
            "base_mean": mean_b,
            "base_ocf": ocf_b,
            "w": 1.0,
            "used_fuse": False,
            "used_h8": False,
            "L": L_exp,
            "yt": yt,
            "classes": pack["classes"],
            "open_set": True,
        }
        Zs = [
            ("exp", zscore_logits(L_exp)),
            ("fwd", zscore_logits(L_fwd)),
            ("h8", zscore_logits(L_h8)),
        ]
        for we, wf, wh in (
            (0.70, 0.00, 0.30),
            (0.55, 0.15, 0.30),
            (0.50, 0.25, 0.25),
            (0.40, 0.40, 0.20),
            (0.70, 0.20, 0.10),
            (0.55, 0.30, 0.15),
            (0.60, 0.40, 0.00),
        ):
            L = we * Zs[0][1] + wf * Zs[1][1] + wh * Zs[2][1]
            ocf, mean, _ = score_mbr(L, pack["classes"], yt, S, bin_pics, memo)
            if mean > best["mean"]:
                best = {
                    **best,
                    "ocf": ocf,
                    "mean": mean,
                    "w": (we, wf, wh),
                    "used_fuse": wf > 0,
                    "used_h8": wh > 0,
                    "L": L,
                }
            _release_mem()
        return best

    log(f"  {mouse}/{task} fuse_safe…")
    sc = fuse_safe(
        L_exp,
        L_fwd,
        pack["classes"],
        yt,
        S,
        bin_pics,
        memo,
        weights=(0.85, 0.70, 0.55),
        n_workers=1,
    )
    sc["yt"] = yt
    sc["classes"] = pack["classes"]
    sc["used_h8"] = False
    return sc


def floor_for(task, mouse):
    if task == "S3":
        return CHAMP[f"S3/{mouse}"]
    return CHAMP[task]


def run_F1_F2(device, bin_pics, S, memo, targets) -> dict:
    """F1/F2: forward LL fuse on S2+S3 both mice, 2-fold; also score S1 open-set.

    Resumes from OUT/ckpt/f{{fold}}_{{mouse}}_{{task}}.npz so overnight OOM
    does not discard completed slots (S3 was the previous killer).
    """
    log("=== F1/F2 Forward LL ⊕ exp03 (+ H8 STA open-set S1 first) ===")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    fold_data = {0: {}, 1: {}}
    for fold in (0, 1):
        proto = build_fold_protocol(root, fold=fold, seed=0)
        for mouse in ("mice1", "mice2"):
            tasks_done = {
                t: load_task_ckpt(fold, mouse, t) for t in ("S1", "S2", "S3")
            }
            if all(v is not None for v in tasks_done.values()):
                log(f"RESUME skip TRAIN {mouse} fold{fold} (all 3 tasks ckpt)")
                fold_data[fold][mouse] = {"tasks": tasks_done}
                for task, sc in tasks_done.items():
                    floor = floor_for(task, mouse)
                    log(
                        f"  {mouse}/{task} f{fold} [ckpt] base={sc['base_mean']:.3f} "
                        f"cand={sc['mean']:.3f} Δtwin={sc['mean']-sc['base_mean']:+.3f} "
                        f"Δchamp={sc['mean']-floor:+.3f} fuse={sc.get('used_fuse')} "
                        f"h8={sc.get('used_h8', False)}"
                    )
                continue

            need = [t for t, v in tasks_done.items() if v is None]
            log(f"TRAIN {mouse} fold{fold} (need {need})…")
            rg = build_rg(proto, mouse)
            pack = train_fold_models(
                device, proto, rg, targets, bin_pics, mouse, EPOCHS_FWD
            )
            log(f"  adapter nparam={pack['nparam']}")
            fold_data[fold][mouse] = {"tasks": dict(tasks_done)}
            for task in ("S1", "S2", "S3"):
                if tasks_done[task] is not None:
                    fold_data[fold][mouse]["tasks"][task] = tasks_done[task]
                    continue
                t0 = time.perf_counter()
                sc = eval_task(
                    device,
                    proto,
                    rg,
                    pack,
                    targets,
                    S,
                    bin_pics,
                    memo,
                    mouse,
                    task,
                    EPOCHS_FWD,
                )
                save_task_ckpt(fold, mouse, task, sc)
                memo.save()  # flush OCF memo after each full-fold eval
                _release_mem()
                floor = floor_for(task, mouse)
                d_champ = sc["mean"] - floor
                d_base = sc["mean"] - sc["base_mean"]
                fold_data[fold][mouse]["tasks"][task] = sc
                log(
                    f"  {mouse}/{task} f{fold} base={sc['base_mean']:.3f} "
                    f"cand={sc['mean']:.3f} Δtwin={d_base:+.3f} Δchamp={d_champ:+.3f} "
                    f"rec={sc['base_rec']:.3f}→{sc['rec']:.3f} "
                    f"fuse={sc.get('used_fuse')} w={sc.get('w')} "
                    f"h8={sc.get('used_h8', False)} {time.perf_counter()-t0:.0f}s"
                )

    # Gate slots
    slots, kept = {}, []
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            key = f"{task}/{mouse}"
            t0 = fold_data[0][mouse]["tasks"][task]
            t1 = fold_data[1][mouse]["tasks"][task]
            floor = floor_for(task, mouse)
            # Early: Fold-0 must beat champ by +0.10 OR beat twin by +0.15
            if not (t0["mean"] >= floor + 0.10 or t0["mean"] >= t0["base_mean"] + 0.15):
                slots[key] = {
                    "verdict": "KILL",
                    "reason": "fold0_weak_vs_champ_and_twin",
                    "cand0": t0["mean"],
                    "base0": t0["base_mean"],
                    "floor": floor,
                }
                log(f"GATE {key} KILL fold0_weak")
                continue
            gate = slot_gate(
                ocf_cand_fold0=t0["ocf"],
                ocf_base_fold0=t0["base_ocf"],
                ocf_cand_fold1=t1["ocf"],
                ocf_base_fold1=t1["base_ocf"],
                min_delta=0.20,
                min_z=2.5,
            )
            mean2 = 0.5 * (t0["mean"] + t1["mean"])
            champ_d = mean2 - floor
            # Promote path: twin KEEP OR (both folds beat champ abs and mean champΔ≥0.30)
            abs_keep = (
                t0["mean"] >= floor + 0.05
                and t1["mean"] >= floor + 0.05
                and champ_d >= 0.30
            )
            keep = bool(gate["keep"] or abs_keep)
            gate["verdict"] = "KEEP" if keep else "KILL"
            gate["champ_delta_2fold"] = champ_d
            gate["mean_cand_2fold"] = mean2
            gate["abs_keep_path"] = abs_keep
            gate["fuse"] = {
                "f0": t0.get("used_fuse"),
                "f1": t1.get("used_fuse"),
                "w0": t0.get("w"),
                "w1": t1.get("w"),
                "h8_0": t0.get("used_h8"),
                "h8_1": t1.get("used_h8"),
            }
            slots[key] = gate
            if keep:
                kept.append(key)
            log(
                f"GATE {key} {gate['verdict']} twinΔ={gate.get('delta_mean', 0):+.3f} "
                f"z={gate.get('paired_z', 0):.2f} champΔ={champ_d:+.3f}"
            )

    out = {"slots": slots, "kept": kept, "epochs_fwd": EPOCHS_FWD}
    (OUT / "F12_gates.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def run_F3_exact_mbr(bin_pics, S, memo) -> dict:
    """Exact-OCF Top-M MBR on fused H6_v2 ⊕ exp03 lattices (no retrain).

    Highest immediate ROI toward 40+: re-decode saved fused logits with exact_mbr.
    """
    log("=== F3 Exact-OCF Top-M MBR (no retrain) ===")
    (OUT / "status.json").write_text(json.dumps({"phase": "F3_exact_mbr"}, indent=2))
    slots, kept = {}, []
    for mouse in ("mice1", "mice2"):
        for task in ("S1", "S2", "S3"):
            key = f"{task}/{mouse}"
            scs = []
            for fold in (0, 1):
                ck = load_task_ckpt(fold, mouse, task)
                if ck is None or "yt" not in ck or "classes" not in ck:
                    log(f"F3 SKIP {key} f{fold}: missing L/yt/classes ckpt")
                    scs = None
                    break
                if "ocf_exact" in ck:
                    ocf_e, mean_e = ck["ocf_exact"], ck["mean_exact"]
                    log(f"  {mouse}/{task} f{fold} exact_mbr [ckpt] mean={mean_e:.3f}")
                else:
                    t0 = time.perf_counter()
                    ocf_e, mean_e, _ = score_exact_mbr(
                        ck["L"], ck["classes"], ck["yt"], S, bin_pics, memo
                    )
                    ck["ocf_exact"] = ocf_e
                    ck["mean_exact"] = mean_e
                    save_task_ckpt(fold, mouse, task, ck)
                    memo.save()
                    log(
                        f"  {mouse}/{task} f{fold} soft={ck['mean']:.3f} "
                        f"exact={mean_e:.3f} Δ={mean_e - ck['mean']:+.3f} "
                        f"{time.perf_counter()-t0:.0f}s"
                    )
                scs.append(
                    {
                        "ocf": ocf_e,
                        "base_ocf": ck["ocf"],  # soft_mbr fused as twin baseline
                        "mean": mean_e,
                        "base_mean": ck["mean"],
                    }
                )
            if scs is None:
                slots[key] = {"verdict": "SKIP", "reason": "incomplete_ckpt"}
                continue
            t0, t1 = scs[0], scs[1]
            floor = floor_for(task, mouse)
            gate = slot_gate(
                ocf_cand_fold0=t0["ocf"],
                ocf_base_fold0=t0["base_ocf"],
                ocf_cand_fold1=t1["ocf"],
                ocf_base_fold1=t1["base_ocf"],
                min_delta=0.20,
                min_z=2.5,
            )
            mean2 = 0.5 * (t0["mean"] + t1["mean"])
            soft2 = 0.5 * (t0["base_mean"] + t1["base_mean"])
            champ_d = mean2 - floor
            abs_keep = (
                t0["mean"] >= floor + 0.05
                and t1["mean"] >= floor + 0.05
                and champ_d >= 0.30
            )
            # Also keep if exact beats soft on both folds with mean Δ≥0.15
            soft_lift = mean2 - soft2
            soft_keep = soft_lift >= 0.15 and t0["mean"] >= t0["base_mean"] and t1["mean"] >= t1["base_mean"]
            keep = bool(gate["keep"] or abs_keep or soft_keep)
            gate["verdict"] = "KEEP" if keep else "KILL"
            gate["champ_delta_2fold"] = champ_d
            gate["mean_exact_2fold"] = mean2
            gate["mean_soft_2fold"] = soft2
            gate["exact_vs_soft"] = soft_lift
            gate["abs_keep_path"] = abs_keep
            gate["soft_keep_path"] = soft_keep
            slots[key] = gate
            if keep:
                kept.append(key)
            log(
                f"GATE_F3 {key} {gate['verdict']} exactΔsoft={soft_lift:+.3f} "
                f"champΔ={champ_d:+.3f} z={gate.get('paired_z', 0):.2f}"
            )
    out = {"slots": slots, "kept": kept, "decode": "exact_mbr"}
    (OUT / "F3_exact_mbr_gates.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def promote(gates: dict, *, exact_gates: dict | None = None) -> dict:
    """SUBMIT_MAX_LOCAL: EM Δ≥+0.30 AND zero S2/S3 slice regressions; else HOLD."""
    log("=== D promote / SUBMIT_MAX_LOCAL gate ===")
    # Prefer Exact-OCF MBR gates when present (higher ROI decode).
    active = exact_gates if exact_gates and exact_gates.get("slots") else gates
    kept = list(active.get("kept") or [])
    task_d = {}
    s23_regress = []
    for task in ("S1", "S2", "S3"):
        ds = []
        for mouse in ("mice1", "mice2"):
            key = f"{task}/{mouse}"
            g = active["slots"].get(key) or {}
            soft_g = (gates.get("slots") or {}).get(key) or {}
            d = float(g.get("champ_delta_2fold") or g.get("delta_mean") or 0)
            if g.get("verdict") == "KEEP":
                ds.append(d)
            else:
                ds.append(0.0)
            # Slice regression: cand mean below soft base or champ floor on S2/S3
            if task in ("S2", "S3"):
                twin_d = float(g.get("delta_mean") or g.get("exact_vs_soft") or 0)
                if g.get("verdict") == "KEEP" and twin_d < -1e-6:
                    s23_regress.append(key)
                # Also flag if soft F12 fused below twin base on a KEEP path
                if soft_g.get("verdict") == "KEEP" and float(soft_g.get("delta_mean") or 0) < -1e-6:
                    s23_regress.append(f"soft:{key}")
        task_d[task] = float(np.mean(ds))
    em_delta = float(np.mean(list(task_d.values())))
    zero_s23_regress = len(s23_regress) == 0
    package_eligible = bool(kept and em_delta >= 0.30 and zero_s23_regress)
    hold_reason = None
    if not package_eligible:
        if em_delta < 0.30:
            hold_reason = f"EMΔ={em_delta:+.4f}<+0.30"
        elif not zero_s23_regress:
            hold_reason = f"S2/S3_regress={s23_regress}"
        elif not kept:
            hold_reason = "no_kept_slots"
        else:
            hold_reason = "HOLD"
    out = {
        "kept": kept,
        "task_delta": task_d,
        "em_delta_est": em_delta,
        "s23_regressions": s23_regress,
        "zero_s23_regress": zero_s23_regress,
        "package_eligible": package_eligible,
        "promote": package_eligible,
        "submit_max_local": package_eligible,
        "verdict": "SUBMIT_MAX_LOCAL" if package_eligible else "HOLD",
        "hold_reason": hold_reason,
        "allow_kaggle_submit": False,
        "tomorrow_submit_ready": package_eligible,
        "aspiration_40": False,
        "path": "forward_encoder_openset",
        "decode": (exact_gates or {}).get("decode") or "soft_mbr",
        "public_lb_floor": 22.63617,
        "champion_em": CHAMP_EM,
        "est_lb_if_promote": 22.63617 + max(em_delta, 0) * 1.1,
        "next_rungs": [
            "Exact-OCF Top-M MBR (F3)",
            "Stroke-AE / glyph-manifold open-set S1 (after H8 STA baseline)",
            "Slice-conditioned τ + length-prior calib (nested CV)",
        ],
        "note": (
            "APPROVE_FORWARD active. SUBMIT_MAX_LOCAL only if EMΔ≥+0.30 "
            "and zero S2/S3 regressions; else HOLD. Submit locked until unlock."
        ),
    }
    (OUT / "promote.json").write_text(json.dumps(out, indent=2))
    checklist = {
        "ALLOW_KAGGLE_SUBMIT": False,
        "must_unlock": True,
        "package_eligible": package_eligible,
        "verdict": out["verdict"],
        "hold_reason": hold_reason,
        "kept": kept,
        "convert": "sources/kaggle_submission_adapter/convert_to_kaggle.py → kaggle_submission.zip",
        "upload": "kaggle_submission.zip only (never PNG zip)",
    }
    (OUT / "tomorrow_submit_checklist.json").write_text(json.dumps(checklist, indent=2))
    log(
        f"D verdict={out['verdict']} EMΔ={em_delta:+.4f} kept={kept} "
        f"s23_ok={zero_s23_regress} tasks={ {k: round(v, 3) for k, v in task_d.items()} } "
        f"SUBMIT_LOCKED hold={hold_reason}"
    )
    return out


def main() -> int:
    t0 = time.perf_counter()
    # Append on resume — do not wipe prior overnight evidence.
    log(f"FORWARD+OPENSET climber start/resume ALLOW_KAGGLE_SUBMIT={ALLOW_KAGGLE_SUBMIT}")
    (OUT / "status.json").write_text(
        json.dumps({"phase": "init", "approve_forward": True}, indent=2)
    )
    device = pick_device()
    log(f"device={device} EPOCHS_FWD={EPOCHS_FWD} n_workers_ocf=1 ckpt={OUT/'ckpt'}")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, len(bin_pics))
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    gates: dict = {"slots": {}, "kept": []}
    exact_gates: dict | None = None
    try:
        (OUT / "status.json").write_text(json.dumps({"phase": "F12"}, indent=2))
        gates = run_F1_F2(device, bin_pics, S, memo, targets)
    except Exception as e:
        log(f"F12 ERROR {e}")
        traceback.print_exc()
        gates = {"slots": {}, "kept": [], "error": str(e)}
        (OUT / "F12_gates.json").write_text(json.dumps(gates, indent=2))

    try:
        exact_gates = run_F3_exact_mbr(bin_pics, S, memo)
    except Exception as e:
        log(f"F3 ERROR {e}")
        traceback.print_exc()
        exact_gates = {"slots": {}, "kept": [], "error": str(e), "decode": "exact_mbr"}
        (OUT / "F3_exact_mbr_gates.json").write_text(json.dumps(exact_gates, indent=2))

    promo = promote(gates, exact_gates=exact_gates)
    memo.save()
    summary = {
        "gates": gates,
        "exact_mbr_gates": exact_gates,
        "promote": promo,
        "elapsed_sec": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
        "path": "forward_encoder_openset",
        "approve_forward": True,
        "rung_order": ["F12_H8STA_fwd_fuse", "F3_exact_mbr", "stroke_AE_later", "tau_calib_later"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (OUT / "status.json").write_text(
        json.dumps({"phase": "done", "promote": promo}, indent=2, default=float)
    )
    log(f"DONE elapsed={summary['elapsed_sec']:.0f}s verdict={promo['verdict']}")
    print(
        json.dumps(
            {
                "kept": promo["kept"],
                "promote": promo["promote"],
                "verdict": promo["verdict"],
                "em": promo["em_delta_est"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
