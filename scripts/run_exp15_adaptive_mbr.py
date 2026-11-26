#!/usr/bin/env python3
"""exp15 / R5: Adaptive Exact-OCF MBR — Day-2 research plan.

Full-fold Val-S1/S2/S3. Comparator:
  - S2 TRANSDUCTIVE: sinkhorn_only (τ_sk=0.5 → soft_mbr τ=1)
  - S1/S3 inductive: prepare_Zi + soft_mbr (τ=0.75, top_m=32, K=64)

ALLOW_KAGGLE_SUBMIT=False. No submissions/ writes. Champion exp10_mt_s2_sinkhorn immutable.
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    PYTHONUNBUFFERED="1",
    PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.0",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.autoresearch.closed_set_cv import (
    CACHE,
    blend,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import load_pictures
from siclink.ocf_approx import softmax_np
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, row_zscore
from siclink.paired_gate import paired_sample_bootstrap_z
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

OUT = ROOT / "runs" / "exp15_adaptive_mbr"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, EPOCHS, SEED = 0.25, 8, 0
TAU_SK, N_SK = 0.5, 20
BASE_TAU, BASE_TOP, BASE_K = 0.75, 32, 64
EXPECTED = {"S1": 340, "S2": 2408, "S3": 7224}
# Fold-0 grids (frozen winners → Fold-1)
TAU_GRID = (0.35, 0.50, 0.75, 1.00, 1.50)
TOP_GRID = (16, 32, 64, 128)
K_GRID = (64, 128, 256)
SK_TAU_GRID = (0.50, 1.00, 1.50, 2.00)
CONF_GRID = (0.0, 0.15, 0.25)  # 0 = always MBR


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G: int = 2748) -> np.ndarray:
    z = np.load(HYBRID)
    Smat = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            Smat[i, j] = max(Smat[i, j], float(v))
    np.fill_diagonal(Smat, 100.0)
    return Smat


def prepare_Zi(L: np.ndarray) -> np.ndarray:
    Zi0 = row_zscore(L)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def sinkhorn_knopp(L: np.ndarray, tau: float = TAU_SK, n_iters: int = N_SK) -> np.ndarray:
    Lz = row_zscore(L)
    M = Lz / float(tau)
    M = M - M.max(axis=1, keepdims=True)
    P = np.exp(M, dtype=np.float64)
    for _ in range(n_iters):
        P /= P.sum(axis=1, keepdims=True).clip(1e-12)
        P /= P.sum(axis=0, keepdims=True).clip(1e-12)
    P /= P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def soft_mbr_gated(Zi, classes, S, *, tau, top_m, K, conf_min: float):
    """MBR with optional confidence gate: if max softmax < conf_min → argmax Zi."""
    classes = np.asarray(classes, np.int64)
    pred = soft_mbr(Zi, classes, S, tau=tau, top_m=top_m, K=K)
    if conf_min <= 0:
        return pred
    p = softmax_np(Zi, tau=tau)
    conf = p.max(axis=1)
    low = conf < float(conf_min)
    if low.any():
        pred = pred.copy()
        pred[low] = classes[Zi[low].argmax(axis=1)]
    return pred


def build_pack(proto, mouse, targets, device):
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    Xrg, y, _ = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    model_rg, classes, p_rg = train_residual_adapter(
        embed_whitened(st, Xrg), y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
    )
    return {
        "rg": rg,
        "cz": cz,
        "st": st,
        "st_cz": st_cz,
        "model_rg": model_rg,
        "model_cz": model_cz,
        "p_rg": p_rg,
        "p_cz": p_cz,
        "classes": classes,
    }


def make_Zi(pack, items, device, *, huber: bool, mode: str):
    """mode: inductive | sinkhorn."""
    Xr = np.stack([pool(pack["rg"], it, huber=huber) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=huber) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    Lrg = adapter_logits(pack["model_rg"], Zq, pack["p_rg"], device)
    Lcz = adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device)
    Llda = Zq @ pack["st"]["centroids_n"].T
    L = blend([Lrg, Lcz, Llda], W_3VIEW)
    yt = np.array([int(it["target"]) for it in items], np.int64)
    if mode == "inductive":
        return prepare_Zi(L), yt
    if mode == "sinkhorn":
        assert L.shape[0] == L.shape[1], L.shape
        P = sinkhorn_knopp(L)
        return np.log(P + 1e-12).astype(np.float32), yt
    raise ValueError(mode)


def score(Zi, classes, yt, S, bin_pics, memo, *, tau, top_m, K, conf_min=0.0):
    pred = soft_mbr_gated(Zi, classes, S, tau=tau, top_m=top_m, K=K, conf_min=conf_min)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=4).astype(np.float32)
    return ocf, float(ocf.mean())


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log("exp15 Adaptive Exact-OCF MBR start ALLOW_KAGGLE_SUBMIT=False")
    log("immutable champion=exp10_mt_s2_sinkhorn LB=24.32489")

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    fold_means = defaultdict(lambda: defaultdict(dict))
    fold_vecs = defaultdict(lambda: defaultdict(dict))
    # cache Zi per (fold,mouse,task,mode)
    zi_cache: dict = {}

    # ---------- Fold-0 sweep ----------
    fold = 0
    proto0 = build_fold_protocol(root, fold=fold)
    log(f"=== FOLD {fold} heldout={proto0['heldout_session']} sweep ===")
    for mouse in ("mice1", "mice2"):
        log(f"  TRAIN {mouse}…")
        pack = build_pack(proto0, mouse, targets, device)
        classes = pack["classes"]

        for tname, key, huber, modes in (
            ("S1", "val_s1", True, ("inductive",)),
            ("S2", "val_s2", True, ("inductive", "sinkhorn")),
            ("S3", "val_s3", False, ("inductive",)),
        ):
            items = [it for it in proto0[key] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[tname]
            for mode in modes:
                Zi, yt = make_Zi(pack, items, device, huber=huber, mode=mode)
                zi_cache[(fold, mouse, tname, mode)] = (Zi, yt, classes)
                # baseline
                if mode == "inductive":
                    b_tau, b_top, b_k, b_name = BASE_TAU, BASE_TOP, BASE_K, "inductive_base"
                else:
                    b_tau, b_top, b_k, b_name = 1.0, BASE_TOP, BASE_K, "sinkhorn_only"
                ocf_b, m_b = score(Zi, classes, yt, S, bin_pics, memo, tau=b_tau, top_m=b_top, K=b_k)
                slot = f"{tname}/{mouse}"
                base_arm = f"{mode}::base"
                fold_means[base_arm][slot][fold] = m_b
                fold_vecs[base_arm][slot][fold] = ocf_b
                log(f"    {slot} {b_name} OCF={m_b:.3f}")

                # tau grid (fixed top/K)
                for tau in TAU_GRID if mode == "inductive" else SK_TAU_GRID:
                    if mode == "inductive" and abs(tau - b_tau) < 1e-9:
                        continue
                    if mode == "sinkhorn" and abs(tau - b_tau) < 1e-9:
                        continue
                    ocf, m = score(Zi, classes, yt, S, bin_pics, memo, tau=tau, top_m=b_top, K=b_k)
                    arm = f"{mode}::tau{tau}"
                    fold_means[arm][slot][fold] = m
                    fold_vecs[arm][slot][fold] = ocf
                    log(f"    {slot} {arm} OCF={m:.3f} Δ={m-m_b:+.3f}")

                # top_m grid @ base tau, K=128 when top grows
                for top in TOP_GRID:
                    if top == b_top:
                        continue
                    K = max(b_k, top)
                    ocf, m = score(Zi, classes, yt, S, bin_pics, memo, tau=b_tau, top_m=top, K=K)
                    arm = f"{mode}::top{top}"
                    fold_means[arm][slot][fold] = m
                    fold_vecs[arm][slot][fold] = ocf
                    log(f"    {slot} {arm} OCF={m:.3f} Δ={m-m_b:+.3f}")

                # K grid @ base tau/top
                for K in K_GRID:
                    if K == b_k:
                        continue
                    ocf, m = score(Zi, classes, yt, S, bin_pics, memo, tau=b_tau, top_m=b_top, K=K)
                    arm = f"{mode}::K{K}"
                    fold_means[arm][slot][fold] = m
                    fold_vecs[arm][slot][fold] = ocf
                    log(f"    {slot} {arm} OCF={m:.3f} Δ={m-m_b:+.3f}")

                # confidence gate @ base
                for conf in CONF_GRID:
                    if conf <= 0:
                        continue
                    ocf, m = score(
                        Zi, classes, yt, S, bin_pics, memo, tau=b_tau, top_m=b_top, K=b_k, conf_min=conf
                    )
                    arm = f"{mode}::conf{conf}"
                    fold_means[arm][slot][fold] = m
                    fold_vecs[arm][slot][fold] = ocf
                    log(f"    {slot} {arm} OCF={m:.3f} Δ={m-m_b:+.3f}")
        memo.save()

    def f0_delta(arm: str, slot: str) -> float:
        base = "sinkhorn::base" if arm.startswith("sinkhorn::") else "inductive::base"
        return float(fold_means[arm][slot][0] - fold_means[base][slot][0])

    # Pick best arm per (task, mode) on Fold-0 mean Δ across mice
    winners: dict[tuple[str, str], str] = {}
    for tname, modes in (("S1", ("inductive",)), ("S2", ("inductive", "sinkhorn")), ("S3", ("inductive",))):
        for mode in modes:
            cands = [a for a in fold_means if a.startswith(f"{mode}::") and a != f"{mode}::base"]
            # only arms that have both mice on F0
            def score_arm(a: str) -> float:
                ds = []
                for mouse in ("mice1", "mice2"):
                    slot = f"{tname}/{mouse}"
                    if 0 not in fold_means[a][slot]:
                        return -1e9
                    ds.append(f0_delta(a, slot))
                return float(np.mean(ds))

            best = max(cands, key=score_arm)
            winners[(tname, mode)] = best
            log(f"WINNER {tname}/{mode} → {best} (F0 mean Δ={score_arm(best):+.3f})")

    # ---------- Fold-1 confirm winners + bases ----------
    fold = 1
    proto1 = build_fold_protocol(root, fold=fold)
    log(f"=== FOLD {fold} heldout={proto1['heldout_session']} confirm ===")
    for mouse in ("mice1", "mice2"):
        log(f"  TRAIN {mouse}…")
        pack = build_pack(proto1, mouse, targets, device)
        classes = pack["classes"]
        for tname, key, huber, modes in (
            ("S1", "val_s1", True, ("inductive",)),
            ("S2", "val_s2", True, ("inductive", "sinkhorn")),
            ("S3", "val_s3", False, ("inductive",)),
        ):
            items = [it for it in proto1[key] if it["mouse"] == mouse]
            assert len(items) == EXPECTED[tname]
            for mode in modes:
                Zi, yt = make_Zi(pack, items, device, huber=huber, mode=mode)
                if mode == "inductive":
                    b_tau, b_top, b_k = BASE_TAU, BASE_TOP, BASE_K
                else:
                    b_tau, b_top, b_k = 1.0, BASE_TOP, BASE_K
                slot = f"{tname}/{mouse}"
                ocf_b, m_b = score(Zi, classes, yt, S, bin_pics, memo, tau=b_tau, top_m=b_top, K=b_k)
                base_arm = f"{mode}::base"
                fold_means[base_arm][slot][fold] = m_b
                fold_vecs[base_arm][slot][fold] = ocf_b

                win = winners[(tname, mode)]
                # parse win into kwargs
                tau, top_m, K, conf = b_tau, b_top, b_k, 0.0
                tag = win.split("::", 1)[1]
                if tag.startswith("tau"):
                    tau = float(tag[3:])
                elif tag.startswith("top"):
                    top_m = int(tag[3:])
                    K = max(b_k, top_m)
                elif tag.startswith("K"):
                    K = int(tag[1:])
                elif tag.startswith("conf"):
                    conf = float(tag[4:])
                ocf, m = score(Zi, classes, yt, S, bin_pics, memo, tau=tau, top_m=top_m, K=K, conf_min=conf)
                fold_means[win][slot][fold] = m
                fold_vecs[win][slot][fold] = ocf
                log(f"    {slot} base={m_b:.3f} {win}={m:.3f} Δ={m-m_b:+.3f}")
        memo.save()

    def two_fold_row(arm: str, slot: str) -> dict:
        base = "sinkhorn::base" if arm.startswith("sinkhorn::") else "inductive::base"
        b0, b1 = fold_means[base][slot][0], fold_means[base][slot][1]
        c0, c1 = fold_means[arm][slot][0], fold_means[arm][slot][1]
        base_m = 0.5 * (b0 + b1)
        cand_m = 0.5 * (c0 + c1)
        d0, d1 = c0 - b0, c1 - b1
        delta = cand_m - base_m
        vb = np.concatenate([fold_vecs[base][slot][0], fold_vecs[base][slot][1]])
        vc = np.concatenate([fold_vecs[arm][slot][0], fold_vecs[arm][slot][1]])
        z = float(paired_sample_bootstrap_z(vc, vb)["z"])
        keep = bool(delta >= 0.30 and z >= 2.5 and d0 > 0 and d1 > 0)
        return {
            "arm": arm,
            "slot": slot,
            "base_ocf": base_m,
            "cand_ocf": cand_m,
            "delta": delta,
            "paired_z": z,
            "f0_delta": d0,
            "f1_delta": d1,
            "verdict": "KEEP" if keep else "KILL",
            "tag": "TRANSDUCTIVE" if arm.startswith("sinkhorn") else "INDUCTIVE",
        }

    table = []
    for (tname, mode), arm in winners.items():
        for mouse in ("mice1", "mice2"):
            table.append(two_fold_row(arm, f"{tname}/{mouse}"))

    # Implied Δ_EM if KEEP spliced onto champion (S1/S3 inductive; S2 sinkhorn branch)
    d_parts = {"S1": 0.0, "S2": 0.0, "S3": 0.0}
    for t in ("S1", "S2", "S3"):
        # prefer sinkhorn winner for S2 if KEEP else inductive
        rows_t = [r for r in table if r["slot"].startswith(t + "/") and r["verdict"] == "KEEP"]
        if t == "S2":
            rows_sk = [r for r in rows_t if r["arm"].startswith("sinkhorn::")]
            rows_t = rows_sk or rows_t
        if not rows_t:
            continue
        # average KEEP deltas across mice (0 if a mouse missing)
        by_m = {}
        for r in rows_t:
            by_m[r["slot"]] = r["delta"]
        vals = [by_m.get(f"{t}/mice1", 0.0), by_m.get(f"{t}/mice2", 0.0)]
        d_parts[t] = float(np.mean(vals))
    delta_em = (d_parts["S1"] + d_parts["S2"] + d_parts["S3"]) / 3.0

    summary = {
        "exp": "exp15_adaptive_mbr",
        "allow_kaggle_submit": False,
        "champion": "exp10_mt_s2_sinkhorn",
        "champion_lb": 24.32489,
        "winners": {f"{t}/{m}": a for (t, m), a in winners.items()},
        "table": table,
        "delta_parts": d_parts,
        "implied_delta_em": delta_em,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print("\n=== exp15 2-Fold Adaptive MBR TABLE ===")
    print(f"{'arm':28s} | {'slot':10s} | base | cand | delta | z | f0Δ | f1Δ | verdict | tag")
    for r in table:
        print(
            f"{r['arm']:28s} | {r['slot']:10s} | {r['base_ocf']:5.2f} | {r['cand_ocf']:5.2f} | "
            f"{r['delta']:+5.2f} | {r['paired_z']:5.2f} | {r['f0_delta']:+5.2f} | {r['f1_delta']:+5.2f} | "
            f"{r['verdict']:4s} | {r['tag']}"
        )
    print(f"Implied Δ_EM if KEEP spliced onto champion: {delta_em:+.3f}")
    print("ALLOW_KAGGLE_SUBMIT=False — no packaging")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
