#!/usr/bin/env python3
"""Count-preserving temporal contrasts vs rate-only (answers C's entanglement).

C used Anscombe early||late 10ms sums — timing entangled with total activity.
This experiment:
  - five 50-ms spike counts per neuron (count_matrix bin_ms=50, binary=False)
  - retain total activity + 4 independent zero-sum Helmert temporal contrasts
  - train-only inner selection of timing scale λ ∈ {0, 0.25, 0.5, 1.0}
  - frozen bank / soft-MBR / official OCF; report R@20 diagnostic separately

Val-S2/S3 Fold-0 both mice. LOCAL_CV ≠ LB. ALLOW_KAGGLE_SUBMIT=False.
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

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, soft_mbr, load_raw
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

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "d5c_count_preserving_temporal_f0"
CUBE = ROOT / ".cache_tmp" / "d5c_count50_cubes"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
BIN_MS = 50
N_BINS = 5  # 0–250 ms
LAM_GRID = (0.0, 0.25, 0.5, 1.0)
EXPECTED = {"S2": 2408, "S3": 7224}
PROMOTE_DELTA = 0.50


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def helmert_4(n=5):
    """4 independent zero-sum contrasts for n=5 bins (Helmert)."""
    H = np.zeros((n - 1, n), dtype=np.float64)
    for i in range(n - 1):
        H[i, : i + 1] = 1.0
        H[i, i + 1] = -(i + 1)
        H[i] /= np.sqrt(np.sum(H[i] ** 2))
    return H.astype(np.float32)


HELMERT = helmert_4(N_BINS)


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


def load_count50(key, block):
    """Return total (N,U) and contrasts (N, 4U) from five 50-ms counts."""
    CUBE.mkdir(parents=True, exist_ok=True)
    p = CUBE / f"{key.replace('/', '__')}.npz"
    if p.exists():
        z = np.load(p)
        return z["total"].astype(np.float32), z["contrasts"].astype(np.float32)
    flat = count_matrix(block, bin_ms=BIN_MS, binary=False, average_trials=True).astype(np.float32)
    # Representation: real spike-count sums in 50ms bins (not binary occupancy).
    flat = apply_vst(flat, "anscombe")
    u = int(block.n_units)
    t = flat.shape[1] // u
    cube = flat.reshape(len(flat), u, t)
    assert t >= N_BINS, (key, t)
    bins = cube[:, :, :N_BINS]  # (N,U,5)
    total = bins.sum(-1)  # (N,U)
    # contrasts: (N,U,4) via einsum with Helmert
    ctr = np.einsum("nut,kt->nuk", bins, HELMERT)  # (N,U,4)
    contrasts = ctr.reshape(len(flat), u * 4)
    if len(flat) > 1:
        for arr in (total, contrasts):
            mu, sd = arr.mean(0), arr.std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            arr[:] = (arr - mu) / sd
    np.savez_compressed(p, total=total, contrasts=contrasts)
    return total.astype(np.float32), contrasts.astype(np.float32)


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
        "recall_at_20": float(np.mean(ranks <= 20)),
    }


def combine(tot_cache, ctr_cache, lam):
    return {k: np.concatenate([tot_cache[k], lam * ctr_cache[k]], 1) for k in tot_cache}


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "hypothesis": "Zero-sum timing contrasts add OCF after retaining total activity",
                "representation": "Anscombe of five 50-ms spike-count bins (not binary occupancy)",
                "features": "total (U) + λ * Helmert4 contrasts (4U); λ train-only inner-selected",
                "lam_grid": list(LAM_GRID),
                "label": "LOCAL_CV_not_LB",
                "note": "C early||late did not separate timing from rate; this does",
            },
            indent=2,
        )
    )
    device = torch.device("cpu")
    log("D5c count-preserving temporal Fold-0")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=device)
    Gfeat = np.asarray(Gfeat, np.float32)
    proto = build_fold_protocol(root, fold=0)

    rows = []
    selections = {}
    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} ===")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        tot, ctr, rg = {}, {}, {}
        for key, block in proto["blocks"].items():
            if not key.startswith(mouse + "/"):
                continue
            t, c = load_count50(key, block)
            tot[key], ctr[key] = t, c
            rg[key] = rank_gauss_block(load_raw(key, block))
            log(f"  cache {key} U={t.shape[1]} ctr_dim={c.shape[1]}")

        # Train-only inner selection: hold one train session for λ pick
        train_sessions = proto["train_sessions"]
        assert len(train_sessions) >= 2
        inner_held = train_sessions[-1]
        inner_fit = [it for it in fit if it["session"] != inner_held]
        inner_val = [it for it in fit if it["session"] == inner_held]
        # collapse multi-member fit items to single-trial pools for inner val OCF proxy via R@20 on Zi
        log(f"  inner λ select held_session={inner_held} n_fit={len(inner_fit)} n_val={len(inner_val)}")

        Xrg, y_rg, _ = explode(rg, fit)
        st_rg = fit_whitened_centroids(Xrg, y_rg, pca_dim=256)
        m_rg, classes_rg, p_rg = train_residual_adapter(
            embed_whitened(st_rg, Xrg), y_rg, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )

        best_lam, best_score = 0.0, -1e9
        lam_scores = {}
        for lam in LAM_GRID:
            feat = combine(tot, ctr, lam)
            Xi, yi = explode_cache(feat, inner_fit)
            st = fit_whitened_centroids(Xi, yi, pca_dim=min(256, Xi.shape[1]))
            model, classes, proto_t = train_residual_adapter(
                embed_whitened(st, Xi), yi, Gfeat, device=device, epochs=max(4, EPOCHS // 2), seed=SEED
            )
            # inner val: pool members
            if not inner_val:
                lam_scores[str(lam)] = None
                continue
            Xv = np.stack([pool_members(feat, it, huber=True) for it in inner_val]).astype(np.float32)
            yv = np.array([int(it["target"]) for it in inner_val], np.int64)
            Z = embed_whitened(st, Xv)
            L = blend([adapter_logits(model, Z, proto_t, device), Z @ st["centroids_n"].T], (0.7, 0.3))
            Zi = prepare_Zi(L)
            rs = rank_stats(Zi, yv, classes)
            score = rs["recall_at_20"]  # train-only selection metric (not outer OCF)
            lam_scores[str(lam)] = score
            log(f"  λ={lam} inner R@20={score:.4f}")
            if score > best_score:
                best_score, best_lam = score, lam
        selections[mouse] = {"best_lam": best_lam, "inner_R20": best_score, "lam_scores": lam_scores}
        log(f"  SELECTED λ={best_lam}")

        # Fit full train_fit at selected λ and rate-only (λ=0)
        packs = {}
        for tag, lam in (("rate_only", 0.0), ("count_preserving", best_lam)):
            feat = combine(tot, ctr, lam)
            X, y = explode_cache(feat, fit)
            st = fit_whitened_centroids(X, y, pca_dim=min(256, X.shape[1]))
            model, classes, proto_t = train_residual_adapter(
                embed_whitened(st, X), y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
            )
            packs[tag] = (st, model, classes, proto_t, feat, lam)

        assert np.array_equal(packs["rate_only"][2], classes_rg)

        for tname, key, huber, n_exp in (
            ("S2", "val_s2", True, EXPECTED["S2"]),
            ("S3", "val_s3", False, EXPECTED["S3"]),
        ):
            items = [it for it in proto[key] if it["mouse"] == mouse]
            assert len(items) == n_exp
            yt = np.array([int(it["target"]) for it in items], np.int64)
            Xrv = np.stack([pool_members(rg, it, huber=huber) for it in items]).astype(np.float32)

            def score_pack(st, model, proto_t, classes, X):
                Z = embed_whitened(st, X)
                L = blend([adapter_logits(model, Z, proto_t, device), Z @ st["centroids_n"].T], (0.7, 0.3))
                Zi = prepare_Zi(L)
                ocf = float(eval_ocf_closed_bank(soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64), yt, bin_pics, memo, n_workers=1).mean())
                return ocf, rank_stats(Zi, yt, classes)

            m_base, r_base = score_pack(st_rg, m_rg, p_rg, classes_rg, Xrv)
            row = {
                "slot": f"{tname}/{mouse}",
                "multiscale_base": m_base,
                "R20_base": r_base["recall_at_20"],
                "selected_lam": best_lam,
            }
            for tag in ("rate_only", "count_preserving"):
                st, model, classes, proto_t, feat, lam = packs[tag]
                Xv = np.stack([pool_members(feat, it, huber=huber) for it in items]).astype(np.float32)
                ocf, rs = score_pack(st, model, proto_t, classes, Xv)
                row[f"{tag}_ocf"] = ocf
                row[f"{tag}_R20"] = rs["recall_at_20"]
                row[f"{tag}_lam"] = lam
            row["delta_cp_vs_rate"] = row["count_preserving_ocf"] - row["rate_only_ocf"]
            row["delta_cp_vs_base"] = row["count_preserving_ocf"] - m_base
            row["delta_rate_vs_base"] = row["rate_only_ocf"] - m_base
            rows.append(row)
            log(
                f"  {tname}/{mouse} base={m_base:.3f} rate={row['rate_only_ocf']:.3f} "
                f"cp={row['count_preserving_ocf']:.3f} Δcp-rate={row['delta_cp_vs_rate']:+.3f} "
                f"R@20 cp={row['count_preserving_R20']:.3f}"
            )
        memo.save()

    # Promote only if count-preserving beats rate-only AND base on both mice for a task
    promote = {}
    for tname in ("S2", "S3"):
        ok = True
        for mouse in ("mice1", "mice2"):
            r = next(x for x in rows if x["slot"] == f"{tname}/{mouse}")
            if r["delta_cp_vs_rate"] < 0.30 or r["delta_cp_vs_base"] < PROMOTE_DELTA:
                ok = False
        promote[tname] = ok

    summary = {
        "exp": "d5c_count_preserving_temporal_f0",
        "fold": 0,
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "label": "LOCAL_CV",
        "verified_lb_unchanged": 24.32489,
        "selections": selections,
        "rows": rows,
        "promote": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== D5c count-preserving Fold-0 ===")
    for r in rows:
        print(
            f"{r['slot']:12s} base={r['multiscale_base']:.2f} rate={r['rate_only_ocf']:.2f} "
            f"cp={r['count_preserving_ocf']:.2f} Δ={r['delta_cp_vs_rate']:+.3f} λ={r['selected_lam']}"
        )
    print(f"promote={promote} selections={selections}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
