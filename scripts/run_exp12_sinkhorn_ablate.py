#!/usr/bin/env python3
"""exp12 / R2: Sinkhorn ablations vs sinkhorn_only on full-fold Val-S2.

TRANSDUCTIVE. Comparator = sinkhorn_only (τ_sk=0.5, n_iters=20 → soft_mbr τ=1).
Arms: τ grid, n_iters, Hungarian hard assign, residual-stopped Sinkhorn.
ALLOW_KAGGLE_SUBMIT=False. CPU default (avoid MPS hang). No submissions/.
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
from siclink.features import load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank, row_zscore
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

TAG = "TRANSDUCTIVE"
OUT = ROOT / "runs" / "exp12_sinkhorn_ablate"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
N_REP, N_K4, N_K9 = 9, 3, 2
EPOCHS_CHAMP, EPOCHS_MT, SEED = 8, 6, 0
TOP_M, N_S2 = 32, 2408
TAU_SK_BASE, N_IT_BASE = 0.5, 20
TAU_GRID = (0.20, 0.35, 0.50, 0.75, 1.00)
ITERS_GRID = (20, 50, 100)


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G=2748):
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def sinkhorn_knopp(L, tau, n_iters=20, tol=0.0):
    """Entropic SK; if tol>0 stop early on max marginal residual."""
    Lz = row_zscore(L)
    M = Lz / float(tau)
    M = M - M.max(axis=1, keepdims=True)
    P = np.exp(M, dtype=np.float64)
    it_used = 0
    for it in range(n_iters):
        P /= P.sum(axis=1, keepdims=True).clip(1e-12)
        P /= P.sum(axis=0, keepdims=True).clip(1e-12)
        it_used = it + 1
        if tol > 0:
            r = np.abs(P.sum(1) - 1).max()
            c = np.abs(P.sum(0) - 1).max()
            if max(r, c) < tol:
                break
    P /= P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32), it_used


def hungarian_assign(L):
    """Hard 1-1 assignment on row-zscored logits (negated cost)."""
    from scipy.optimize import linear_sum_assignment

    Lz = row_zscore(L)
    # maximize Lz ↔ minimize -Lz
    r, c = linear_sum_assignment(-Lz.astype(np.float64))
    pred_idx = np.empty(len(Lz), np.int64)
    pred_idx[r] = c
    return pred_idx


def augment_rows(stack, classes, rng):
    C, R, D = stack.shape
    X1, y1 = stack.reshape(C * R, D), np.repeat(classes, R)
    X4, y4, X9, y9 = [], [], [], []
    for gi in range(C):
        for _ in range(N_K4):
            pick = rng.choice(R, size=min(4, R), replace=False)
            X4.append(stack[gi, pick].mean(0))
            y4.append(classes[gi])
        for _ in range(N_K9):
            pick = rng.choice(R, size=min(8, R), replace=False)
            X9.append(stack[gi, pick].mean(0))
            y9.append(classes[gi])
    return (
        np.concatenate([X1, np.stack(X4), np.stack(X9)], 0),
        np.concatenate([y1, np.asarray(y4, np.int64), np.asarray(y9, np.int64)], 0),
    )


def build_pack(proto, mouse, targets, device):
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
    Xrg, y, _ = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    classes = np.array(sorted(np.unique(y)), np.int64)
    assert len(classes) == N_S2
    by_g: dict[int, list] = {}
    for it in fit:
        for m in it["members"]:
            by_g.setdefault(int(it["target"]), []).append(m)
    D = next(iter(rg.values())).shape[1]
    stack = np.zeros((len(classes), N_REP, D), np.float32)
    g2i = {int(g): i for i, g in enumerate(classes)}
    for g, mems in by_g.items():
        gi = g2i[g]
        reps = [rg[m.block_key][m.sample_index] for m in mems[:N_REP]]
        while len(reps) < N_REP:
            reps.append(reps[len(reps) % max(len(reps), 1)])
        stack[gi] = np.stack(reps[:N_REP], 0)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS_CHAMP // 2), seed=SEED
    )
    rng = np.random.default_rng(SEED)
    X_mt, y_mt = augment_rows(stack, classes, rng)
    model_mt, cls_mt, p_mt = train_residual_adapter(
        embed_whitened(st, X_mt), y_mt, targets, device=device, epochs=EPOCHS_MT, seed=SEED
    )
    assert np.array_equal(cls_mt, classes)
    return dict(
        rg=rg, cz=cz, st=st, st_cz=st_cz, model_mt=model_mt, model_cz=model_cz,
        p_mt=p_mt, p_cz=p_cz, classes=classes,
    )


def fused_L(pack, items, device):
    Xr = np.stack([pool(pack["rg"], it, huber=True) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=True) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    L = blend(
        [
            adapter_logits(pack["model_mt"], Zq, pack["p_mt"], device),
            adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device),
            Zq @ pack["st"]["centroids_n"].T,
        ],
        W_3VIEW,
    )
    yt = np.array([int(it["target"]) for it in items], np.int64)
    return L, yt


def score_from_P(P, classes, yt, S, bin_pics, memo):
    Zi = np.log(P + 1e-12).astype(np.float32)
    pred = soft_mbr(Zi, classes, S, tau=1.0, top_m=TOP_M, K=64)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=4).astype(np.float32)
    return ocf, float(ocf.mean())


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")  # avoid MPS hang
    log(f"{TAG} exp12 Sinkhorn ablate start device={device} ALLOW_KAGGLE_SUBMIT=False")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    fold_means = defaultdict(lambda: defaultdict(dict))
    fold_vecs = defaultdict(lambda: defaultdict(dict))

    # Fold-0 sweep
    for fold in (0,):
        proto = build_fold_protocol(root, fold=fold)
        log(f"=== FOLD {fold} heldout={proto['heldout_session']} ===")
        for mouse in ("mice1", "mice2"):
            log(f"  TRAIN MT {mouse}…")
            pack = build_pack(proto, mouse, targets, device)
            items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
            assert len(items) == N_S2
            L, yt = fused_L(pack, items, device)
            classes = pack["classes"]
            slot = f"S2/{mouse}"

            P0, _ = sinkhorn_knopp(L, TAU_SK_BASE, N_IT_BASE)
            ocf_b, m_b = score_from_P(P0, classes, yt, S, bin_pics, memo)
            fold_means["sinkhorn_only"][slot][fold] = m_b
            fold_vecs["sinkhorn_only"][slot][fold] = ocf_b
            log(f"    {slot} sinkhorn_only OCF={m_b:.3f}")

            for tau in TAU_GRID:
                if abs(tau - TAU_SK_BASE) < 1e-9:
                    continue
                P, _ = sinkhorn_knopp(L, tau, N_IT_BASE)
                ocf, m = score_from_P(P, classes, yt, S, bin_pics, memo)
                arm = f"tau{tau}"
                fold_means[arm][slot][fold] = m
                fold_vecs[arm][slot][fold] = ocf
                log(f"    {slot} {arm} OCF={m:.3f} Δ={m-m_b:+.3f}")

            for nit in ITERS_GRID:
                if nit == N_IT_BASE:
                    continue
                P, used = sinkhorn_knopp(L, TAU_SK_BASE, nit)
                ocf, m = score_from_P(P, classes, yt, S, bin_pics, memo)
                arm = f"iters{nit}"
                fold_means[arm][slot][fold] = m
                fold_vecs[arm][slot][fold] = ocf
                log(f"    {slot} {arm} OCF={m:.3f} Δ={m-m_b:+.3f} used={used}")

            # residual-stopped
            P, used = sinkhorn_knopp(L, TAU_SK_BASE, n_iters=200, tol=1e-4)
            ocf, m = score_from_P(P, classes, yt, S, bin_pics, memo)
            fold_means["tol1e-4"][slot][fold] = m
            fold_vecs["tol1e-4"][slot][fold] = ocf
            log(f"    {slot} tol1e-4 OCF={m:.3f} Δ={m-m_b:+.3f} used={used}")

            # Hungarian hard
            idx = hungarian_assign(L)
            pred = classes[idx]
            ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=4).astype(np.float32)
            m = float(ocf.mean())
            fold_means["hungarian"][slot][fold] = m
            fold_vecs["hungarian"][slot][fold] = ocf
            log(f"    {slot} hungarian OCF={m:.3f} Δ={m-m_b:+.3f}")
        memo.save()

    def f0_delta(arm):
        return float(np.mean([
            fold_means[arm][f"S2/{m}"][0] - fold_means["sinkhorn_only"][f"S2/{m}"][0]
            for m in ("mice1", "mice2")
        ]))

    cands = [a for a in fold_means if a != "sinkhorn_only"]
    best = max(cands, key=f0_delta)
    log(f"WINNER → {best} F0 mean Δ={f0_delta(best):+.3f}")

    # Fold-1 confirm best + base only
    fold = 1
    proto = build_fold_protocol(root, fold=fold)
    log(f"=== FOLD {fold} heldout={proto['heldout_session']} confirm {best} ===")
    for mouse in ("mice1", "mice2"):
        log(f"  TRAIN MT {mouse}…")
        pack = build_pack(proto, mouse, targets, device)
        items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        L, yt = fused_L(pack, items, device)
        classes = pack["classes"]
        slot = f"S2/{mouse}"
        P0, _ = sinkhorn_knopp(L, TAU_SK_BASE, N_IT_BASE)
        ocf_b, m_b = score_from_P(P0, classes, yt, S, bin_pics, memo)
        fold_means["sinkhorn_only"][slot][fold] = m_b
        fold_vecs["sinkhorn_only"][slot][fold] = ocf_b

        if best.startswith("tau"):
            tau = float(best[3:])
            P, _ = sinkhorn_knopp(L, tau, N_IT_BASE)
            ocf, m = score_from_P(P, classes, yt, S, bin_pics, memo)
        elif best.startswith("iters"):
            nit = int(best[5:])
            P, _ = sinkhorn_knopp(L, TAU_SK_BASE, nit)
            ocf, m = score_from_P(P, classes, yt, S, bin_pics, memo)
        elif best == "tol1e-4":
            P, _ = sinkhorn_knopp(L, TAU_SK_BASE, 200, tol=1e-4)
            ocf, m = score_from_P(P, classes, yt, S, bin_pics, memo)
        elif best == "hungarian":
            pred = classes[hungarian_assign(L)]
            ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=4).astype(np.float32)
            m = float(ocf.mean())
        else:
            raise ValueError(best)
        fold_means[best][slot][fold] = m
        fold_vecs[best][slot][fold] = ocf
        log(f"    {slot} base={m_b:.3f} {best}={m:.3f} Δ={m-m_b:+.3f}")
    memo.save()

    table = []
    for mouse in ("mice1", "mice2"):
        slot = f"S2/{mouse}"
        b0, b1 = fold_means["sinkhorn_only"][slot][0], fold_means["sinkhorn_only"][slot][1]
        c0, c1 = fold_means[best][slot][0], fold_means[best][slot][1]
        base_m, cand_m = 0.5 * (b0 + b1), 0.5 * (c0 + c1)
        d0, d1 = c0 - b0, c1 - b1
        delta = cand_m - base_m
        vb = np.concatenate([fold_vecs["sinkhorn_only"][slot][0], fold_vecs["sinkhorn_only"][slot][1]])
        vc = np.concatenate([fold_vecs[best][slot][0], fold_vecs[best][slot][1]])
        z = float(paired_sample_bootstrap_z(vc, vb)["z"])
        keep = bool(delta >= 0.30 and z >= 2.5 and d0 > 0 and d1 > 0)
        table.append(dict(
            arm=best, slot=slot, base_sinkhorn=base_m, cand_ocf=cand_m, delta=delta,
            paired_z=z, f0_delta=d0, f1_delta=d1, verdict="KEEP" if keep else "KILL", tag=TAG,
        ))

    d_em = 0.0
    if all(r["verdict"] == "KEEP" for r in table):
        d_em = float(np.mean([r["delta"] for r in table])) / 3.0
    elif any(r["verdict"] == "KEEP" for r in table):
        # per-mouse splice
        d_em = float(np.mean([r["delta"] if r["verdict"] == "KEEP" else 0.0 for r in table])) / 3.0

    summary = dict(
        exp="exp12_sinkhorn_ablate", tag=TAG, best=best, table=table,
        implied_delta_em=d_em, allow_kaggle_submit=False,
        champion="exp10_mt_s2_sinkhorn", champion_lb=24.32489,
        elapsed_s=time.perf_counter() - t0,
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n=== {TAG} exp12 Val-S2 vs sinkhorn_only ===")
    print(f"{'arm':16s} | {'slot':10s} | base_sk | cand | delta | z | f0Δ | f1Δ | verdict")
    for r in table:
        print(
            f"{r['arm']:16s} | {r['slot']:10s} | {r['base_sinkhorn']:6.2f} | {r['cand_ocf']:5.2f} | "
            f"{r['delta']:+5.2f} | {r['paired_z']:5.2f} | {r['f0_delta']:+5.2f} | {r['f1_delta']:+5.2f} | {r['verdict']}"
        )
    print(f"Implied Δ_EM over champion: {d_em:+.3f}")
    print("ALLOW_KAGGLE_SUBMIT=False — no packaging")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
