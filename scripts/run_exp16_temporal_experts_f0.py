#!/usr/bin/env python3
"""exp16 / R6: Temporal feature experts vs multiscale_v2 base (Fold-0 Val-S2/S3).

Experts (INDUCTIVE):
  rc5     — 5ms Anscombe × raised-cosine (8) + coarse 40ms
  latwin  — mouse-specific latency window @5ms + rate/burst
  deriv   — 10ms Anscombe + temporal Δ + peak-bin latency

Fuse: Zi' = (1-α) Zi_base + α Zi_expert, α∈{0.25,0.5,0.75}.
Protocol: score all arms on S2; pick top shared arms by meanΔ; score those + base on S3.
Gate: Δ≥+0.30 both mice on a task → Fold-1 later.
ALLOW_KAGGLE_SUBMIT=False. CPU. No packaging.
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

from siclink.autoresearch.closed_set_cv import (
    CACHE,
    blend,
    explode,
    load_raw,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import apply_vst, count_matrix, load_pictures, raised_cosine_basis
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore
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

OUT = ROOT / "runs" / "exp16_temporal_experts_f0"
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
ALPHA_GRID = (0.25, 0.50, 0.75)
EXPECTED = {"S2": 2408, "S3": 7224}
LAT_MS = {"mice1": (60, 180), "mice2": (25, 80)}
EXPERTS = ("rc5", "latwin", "deriv")
S3_TOP_K = 3  # shared arms (by S2 meanΔ) evaluated on S3 besides base


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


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


def _cube(block, bin_ms: int) -> np.ndarray:
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    T = flat.shape[1] // block.n_units
    return flat.reshape(len(block), block.n_units, T)


def feat_rc5(block) -> np.ndarray:
    cube = _cube(block, 5)
    win = cube[:, :, 4:44]  # 20–220 ms
    B = raised_cosine_basis(win.shape[2], n_basis=8)
    proj = np.einsum("nut,tb->nub", win, B)
    proj = apply_vst(proj.reshape(len(block), -1), "anscombe")
    coarse = apply_vst(_cube(block, 40)[:, :, :6].reshape(len(block), -1), "anscombe")
    rate = win.mean(axis=(1, 2)).reshape(-1, 1)
    burst = win.max(axis=2).mean(axis=1).reshape(-1, 1)
    return np.concatenate([proj, coarse, rate, burst], 1).astype(np.float32)


def feat_latwin(block, mouse: str) -> np.ndarray:
    cube = _cube(block, 5)
    t0_ms, t1_ms = LAT_MS[mouse]
    t0, t1 = t0_ms // 5, t1_ms // 5
    win = cube[:, :, t0:t1]
    flat = apply_vst(win.reshape(len(block), -1), "anscombe")
    rate = win.mean(axis=(1, 2)).reshape(-1, 1)
    burst = win.max(axis=2).mean(axis=1).reshape(-1, 1)
    peak = (np.argmax(win, axis=2).astype(np.float32) * 5.0 + t0_ms) / 250.0
    return np.concatenate([flat, rate, burst, peak], 1).astype(np.float32)


def feat_deriv(block) -> np.ndarray:
    cube = _cube(block, 10)
    win = cube[:, :, 2:22]
    flat = apply_vst(win.reshape(len(block), -1), "anscombe")
    d1 = np.diff(win, axis=2)
    d_energy = apply_vst(np.abs(d1).reshape(len(block), -1), "anscombe")
    peak = (np.argmax(win, axis=2).astype(np.float32) * 10.0 + 20.0) / 250.0
    rate = win.mean(axis=(1, 2)).reshape(-1, 1)
    return np.concatenate([flat, d_energy, peak, rate], 1).astype(np.float32)


def load_temporal(key: str, block, expert: str, mouse: str) -> np.ndarray:
    FEAT.mkdir(parents=True, exist_ok=True)
    p = FEAT / f"{expert}__{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    if expert == "rc5":
        X = feat_rc5(block)
    elif expert == "latwin":
        X = feat_latwin(block, mouse)
    elif expert == "deriv":
        X = feat_deriv(block)
    else:
        raise ValueError(expert)
    np.savez_compressed(p, X=X)
    return X.astype(np.float32)


def build_view_pack(feat_cache: dict, fit_items, targets, device, epochs=EPOCHS):
    rg, cz = {}, {}
    for key, raw in feat_cache.items():
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
    Xrg, y, _ = explode(rg, fit_items)
    Xcz, _, _ = explode(cz, fit_items)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    Zw = embed_whitened(st, Xrg)
    model_rg, classes, p_rg = train_residual_adapter(
        Zw, y, targets, device=device, epochs=epochs, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, epochs // 2), seed=SEED
    )
    return dict(
        rg=rg, cz=cz, st=st, st_cz=st_cz,
        model_rg=model_rg, model_cz=model_cz, p_rg=p_rg, p_cz=p_cz, classes=classes,
    )


def logits_for(pack, items, device, *, huber: bool) -> np.ndarray:
    Xr = np.stack([pool(pack["rg"], it, huber=huber) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=huber) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    return blend(
        [
            adapter_logits(pack["model_rg"], Zq, pack["p_rg"], device),
            adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device),
            Zq @ pack["st"]["centroids_n"].T,
        ],
        W_3VIEW,
    )


def score_Zi(Zi, classes, yt, S, bin_pics, memo) -> float:
    pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
    return float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())


def make_Zi_map(packs, items, device, huber: bool) -> dict[str, np.ndarray]:
    Zi_base = prepare_Zi(logits_for(packs["base"], items, device, huber=huber))
    out = {"base": Zi_base}
    for ex in EXPERTS:
        Zi_ex = prepare_Zi(logits_for(packs[ex], items, device, huber=huber))
        out[ex] = Zi_ex
        for a in ALPHA_GRID:
            out[f"fuse_{ex}_a{a}"] = (1.0 - a) * Zi_base + a * Zi_ex
    return out


def eval_arms(Zi_map, arm_names, classes, yt, S, bin_pics, memo, m_base: float | None = None):
    if m_base is None:
        m_base = score_Zi(Zi_map["base"], classes, yt, S, bin_pics, memo)
    slot = {"base": m_base}
    best = {"arm": "base", "ocf": m_base, "delta": 0.0}
    for name in arm_names:
        if name == "base":
            continue
        m = score_Zi(Zi_map[name], classes, yt, S, bin_pics, memo)
        d = m - m_base
        slot[name] = m
        log(f"    {name}={m:.3f} Δ={d:+.3f}")
        if d > best["delta"]:
            best = {"arm": name, "ocf": m, "delta": d}
    slot["best"] = best
    return slot


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log(f"exp16 temporal experts Fold-0 device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    proto = build_fold_protocol(root, fold=0)

    all_arms = list(EXPERTS) + [f"fuse_{ex}_a{a}" for ex in EXPERTS for a in ALPHA_GRID]
    packs_by_mouse = {}
    s2_slots = {}
    s2_deltas: dict[str, list[float]] = {a: [] for a in all_arms}

    # --- Phase 1: train + full S2 ---
    for mouse in ("mice1", "mice2"):
        log(f"TRAIN {mouse}…")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        base_raw = {
            key: load_raw(key, block)
            for key, block in proto["blocks"].items()
            if key.startswith(mouse + "/")
        }
        packs = {"base": build_view_pack(base_raw, fit, targets, device)}
        for ex in EXPERTS:
            log(f"  feat+train expert={ex}")
            raw = {
                key: load_temporal(key, block, ex, mouse)
                for key, block in proto["blocks"].items()
                if key.startswith(mouse + "/")
            }
            packs[ex] = build_view_pack(raw, fit, targets, device)
        packs_by_mouse[mouse] = packs
        classes = packs["base"]["classes"]

        items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        assert len(items) == EXPECTED["S2"]
        yt = np.array([int(it["target"]) for it in items], np.int64)
        log(f"  eval S2 n={len(items)}…")
        Zi_map = make_Zi_map(packs, items, device, huber=True)
        m_base = score_Zi(Zi_map["base"], classes, yt, S, bin_pics, memo)
        log(f"    base={m_base:.3f}")
        slot = eval_arms(Zi_map, all_arms, classes, yt, S, bin_pics, memo, m_base=m_base)
        s2_slots[mouse] = slot
        for a in all_arms:
            s2_deltas[a].append(slot[a] - m_base)
        log(
            f"  {mouse}/S2 best={slot['best']['arm']} "
            f"OCF={slot['best']['ocf']:.3f} Δ={slot['best']['delta']:+.3f}"
        )
        memo.save()

    shared = sorted(
        ((k, float(np.mean(v))) for k, v in s2_deltas.items()),
        key=lambda x: -x[1],
    )
    s3_arms = [k for k, _ in shared[:S3_TOP_K]]
    log(f"S2 shared-arm ranking (meanΔ): {shared[:8]}")
    log(f"S3 shortlist arms: {s3_arms}")

    # --- Phase 2: S3 base + shortlist ---
    s3_slots = {}
    for mouse in ("mice1", "mice2"):
        packs = packs_by_mouse[mouse]
        classes = packs["base"]["classes"]
        items = [it for it in proto["val_s3"] if it["mouse"] == mouse]
        assert len(items) == EXPECTED["S3"]
        yt = np.array([int(it["target"]) for it in items], np.int64)
        log(f"  eval S3 {mouse} n={len(items)} arms={s3_arms}…")
        Zi_map = make_Zi_map(packs, items, device, huber=False)
        m_base = score_Zi(Zi_map["base"], classes, yt, S, bin_pics, memo)
        log(f"    base={m_base:.3f}")
        slot = eval_arms(Zi_map, s3_arms, classes, yt, S, bin_pics, memo, m_base=m_base)
        s3_slots[mouse] = slot
        log(
            f"  {mouse}/S3 best={slot['best']['arm']} "
            f"OCF={slot['best']['ocf']:.3f} Δ={slot['best']['delta']:+.3f}"
        )
        memo.save()

    results = {"mice1": {"S2": s2_slots["mice1"], "S3": s3_slots["mice1"]},
               "mice2": {"S2": s2_slots["mice2"], "S3": s3_slots["mice2"]}}

    summary_rows = []
    promote = {}
    for tname in ("S2", "S3"):
        deltas = []
        for mouse in ("mice1", "mice2"):
            sc = results[mouse][tname]
            deltas.append(sc["best"]["delta"])
            summary_rows.append(
                {
                    "slot": f"{tname}/{mouse}",
                    "base": sc["base"],
                    "best_arm": sc["best"]["arm"],
                    "best_ocf": sc["best"]["ocf"],
                    "delta": sc["best"]["delta"],
                    "arms": {k: float(v) for k, v in sc.items() if k != "best"},
                }
            )
        promote[tname] = bool(all(d >= 0.30 for d in deltas))
        log(f"TASK {tname} promote_Fold1={promote[tname]} meanΔ={float(np.mean(deltas)):+.3f}")

    # shared-arm KEEP check on S2 (same arm both mice)
    shared_promote = {}
    for arm, _ in shared[:S3_TOP_K]:
        ds = [s2_slots[m][arm] - s2_slots[m]["base"] for m in ("mice1", "mice2")]
        shared_promote[arm] = bool(all(d >= 0.30 for d in ds))
        # S3 same arm
        if arm in s3_slots["mice1"] and arm in s3_slots["mice2"]:
            ds3 = [s3_slots[m][arm] - s3_slots[m]["base"] for m in ("mice1", "mice2")]
            shared_promote[f"{arm}|S3"] = bool(all(d >= 0.30 for d in ds3))

    summary = {
        "exp": "exp16_temporal_experts_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "champion": "exp10_mt_s2_sinkhorn",
        "rows": summary_rows,
        "s2_shared_arm_mean_delta": shared,
        "s3_shortlist": s3_arms,
        "shared_promote": shared_promote,
        "promote": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== exp16 R6 Fold-0 ===")
    for r in summary_rows:
        print(
            f"{r['slot']:12s} base={r['base']:.2f} "
            f"{r['best_arm']}={r['best_ocf']:.2f} Δ={r['delta']:+.3f}"
        )
    print(f"promote={promote} shared_promote={shared_promote}")
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
