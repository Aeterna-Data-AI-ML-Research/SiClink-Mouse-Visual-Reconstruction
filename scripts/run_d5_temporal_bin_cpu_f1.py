#!/usr/bin/env python3
"""Overnight Exp C Fold-1 confirmation (CPU): same settings as F0, untouched partition.

Selection evidence = Fold-0. This fold is confirmation only — no retune.
Capacity-match bug noted: control PCA width = U not 2U; reported as-is.
ALLOW_KAGGLE_SUBMIT=False. No lock overwrite.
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
from sklearn.decomposition import PCA

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, soft_mbr
from siclink.exp03_model import adapter_logits, train_residual_adapter
from siclink.features import apply_vst, count_matrix, load_pictures
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, eval_ocf_closed_bank, huber_pool_trials, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import (
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)
from siclink.autoresearch.closed_set_cv import load_raw

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "d5_temporal_bin_cpu_f1"
CUBE = ROOT / ".cache_tmp" / "d5_temporal_cubes"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
BIN_MS = 10
FOLD = 1
EXPECTED = {"S2": 2408, "S3": 7224}
PROMOTE_DELTA = 0.50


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


def load_early_late(key, block):
    CUBE.mkdir(parents=True, exist_ok=True)
    p = CUBE / f"{key.replace('/', '__')}.npz"
    if p.exists():
        z = np.load(p)
        return z["early"].astype(np.float32), z["late"].astype(np.float32), z["full"].astype(np.float32)
    flat = count_matrix(block, bin_ms=BIN_MS, binary=False, average_trials=True).astype(np.float32)
    flat = apply_vst(flat, "anscombe")
    u = int(block.n_units)
    t = flat.shape[1] // u
    cube = flat.reshape(len(flat), u, t)
    e = cube[:, :, :10].sum(-1)
    la = cube[:, :, 10:25].sum(-1)
    full = cube.sum(-1)
    if len(flat) > 1:
        for arr in (e, la, full):
            mu, sd = arr.mean(0), arr.std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            arr[:] = (arr - mu) / sd
    np.savez_compressed(p, early=e, late=la, full=full)
    return e.astype(np.float32), la.astype(np.float32), full.astype(np.float32)


def pool_members(cache, item, huber=False):
    xs = [cache[m.block_key][m.sample_index] for m in item["members"]]
    if huber and len(xs) > 1:
        return huber_pool_trials(xs)
    return np.mean(np.stack(xs, 0), 0).astype(np.float32)


def explode_cache(cache, items):
    xs, ys = [], []
    for it in items:
        for m in it["members"]:
            xs.append(cache[m.block_key][m.sample_index])
            ys.append(int(it["target"]))
    return np.stack(xs).astype(np.float32), np.asarray(ys, np.int64)


def rank_stats(logits, yt, classes):
    cls_to_col = {int(c): i for i, c in enumerate(classes)}
    ranks = []
    for i, y in enumerate(yt):
        col = cls_to_col.get(int(y))
        if col is None:
            ranks.append(len(classes))
            continue
        order = np.argsort(-logits[i])
        ranks.append(int(np.where(order == col)[0][0]) + 1)
    ranks = np.asarray(ranks, np.float64)
    return {
        "median_gt_rank": float(np.median(ranks)),
        "mean_gt_rank": float(np.mean(ranks)),
        "recall_at_5": float(np.mean(ranks <= 5)),
        "recall_at_20": float(np.mean(ranks <= 20)),
        "recall_at_100": float(np.mean(ranks <= 100)),
    }


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "hypothesis": "Fold-1 confirmation of frozen F0 early/late temporal settings",
                "selection_fold": 0,
                "confirmation_fold": 1,
                "label": "CONFIRMATION_LOCAL_CV_not_LB",
                "capacity_match_bug": "control PCA width = U not 2U (as in F0)",
            },
            indent=2,
        )
    )
    device = torch.device("cpu")
    log(f"D5 temporal-bin CPU Fold-{FOLD} CONFIRMATION")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=device)
    Gfeat = np.asarray(Gfeat, np.float32)
    proto = build_fold_protocol(root, fold=FOLD)

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} held={proto['heldout_session']} ===")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        early, late, full, rg = {}, {}, {}, {}
        for key, block in proto["blocks"].items():
            if not key.startswith(mouse + "/"):
                continue
            e, la, fu = load_early_late(key, block)
            early[key], late[key], full[key] = e, la, fu
            rg[key] = rank_gauss_block(load_raw(key, block))
            log(f"  cache {key} U={e.shape[1]}")

        temp = {k: np.concatenate([early[k], late[k]], 1) for k in early}
        Xf, y = explode_cache(full, fit)
        Xt, yt = explode_cache(temp, fit)
        assert np.array_equal(y, yt)
        d_t = Xt.shape[1]
        pca = PCA(n_components=min(d_t, Xf.shape[1], Xf.shape[0] - 1), random_state=SEED)
        Xf_m = pca.fit_transform(Xf).astype(np.float32)
        ctrl = {k: pca.transform(v).astype(np.float32) for k, v in full.items()}

        st_t = fit_whitened_centroids(Xt, y, pca_dim=min(256, d_t))
        st_c = fit_whitened_centroids(Xf_m, y, pca_dim=min(256, d_t))
        Xrg, y_rg, _ = explode(rg, fit)
        st_rg = fit_whitened_centroids(Xrg, y_rg, pca_dim=256)

        m_t, classes, p_t = train_residual_adapter(
            embed_whitened(st_t, Xt), y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        m_c, _, p_c = train_residual_adapter(
            embed_whitened(st_c, Xf_m), y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        m_rg, classes_rg, p_rg = train_residual_adapter(
            embed_whitened(st_rg, Xrg), y_rg, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        assert np.array_equal(classes, classes_rg)

        for tname, key, huber, n_exp in (
            ("S2", "val_s2", True, EXPECTED["S2"]),
            ("S3", "val_s3", False, EXPECTED["S3"]),
        ):
            items = [it for it in proto[key] if it["mouse"] == mouse]
            assert len(items) == n_exp, (tname, mouse, len(items), n_exp)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Xtv = np.stack([pool_members(temp, it, huber=huber) for it in items]).astype(np.float32)
            Xcv = np.stack([pool_members(ctrl, it, huber=huber) for it in items]).astype(np.float32)
            Xrv = np.stack([pool_members(rg, it, huber=huber) for it in items]).astype(np.float32)

            def score_pack(st, model, proto_t, X):
                Z = embed_whitened(st, X)
                L = blend([adapter_logits(model, Z, proto_t, device), Z @ st["centroids_n"].T], (0.7, 0.3))
                Zi = prepare_Zi(L)
                pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
                ocf = float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())
                return ocf, rank_stats(Zi, yt, classes)

            m_base, r_base = score_pack(st_rg, m_rg, p_rg, Xrv)
            m_temp, r_temp = score_pack(st_t, m_t, p_t, Xtv)
            m_ctrl, r_ctrl = score_pack(st_c, m_c, p_c, Xcv)
            row = {
                "slot": f"{tname}/{mouse}",
                "multiscale_base": m_base,
                "temporal_early_late": m_temp,
                "pooled_pca_control": m_ctrl,
                "delta_vs_base": m_temp - m_base,
                "delta_vs_control": m_temp - m_ctrl,
                "feat_dim_temporal": int(d_t),
                "feat_dim_control": int(Xf_m.shape[1]),
                "R20_base": r_base["recall_at_20"],
                "R20_temporal": r_temp["recall_at_20"],
                "R20_control": r_ctrl["recall_at_20"],
                "rank_temporal": r_temp,
            }
            rows.append(row)
            log(
                f"  {tname}/{mouse} base={m_base:.3f} temp={m_temp:.3f} ctrl={m_ctrl:.3f} "
                f"Δb={row['delta_vs_base']:+.3f} Δc={row['delta_vs_control']:+.3f} "
                f"R@20 {r_base['recall_at_20']:.3f}→{r_temp['recall_at_20']:.3f}"
            )
        memo.save()

    promote = {}
    for tname in ("S2", "S3"):
        ok = True
        for mouse in ("mice1", "mice2"):
            r = next(x for x in rows if x["slot"] == f"{tname}/{mouse}")
            if r["delta_vs_base"] < PROMOTE_DELTA or r["delta_vs_control"] < 0.30:
                ok = False
        promote[tname] = ok
        log(f"TASK {tname} promote={ok}")

    summary = {
        "exp": "d5_temporal_bin_cpu_f1",
        "fold": FOLD,
        "role": "CONFIRMATION",
        "selection_evidence": "runs/d5_temporal_bin_cpu_f0",
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "label": "LOCAL_CV",
        "verified_lb_unchanged": 24.32489,
        "rows": rows,
        "promote": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n=== D5 Fold-{FOLD} CONFIRMATION ===")
    for r in rows:
        print(
            f"{r['slot']:12s} base={r['multiscale_base']:.2f} temp={r['temporal_early_late']:.2f} "
            f"Δb={r['delta_vs_base']:+.3f} R@20={r['R20_temporal']:.3f}"
        )
    print(f"promote={promote} ALLOW=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
