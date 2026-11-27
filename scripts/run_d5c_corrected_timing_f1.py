#!/usr/bin/env python3
"""Codex review_02 next action: corrected count-preserving timing on Fold-1.

Frozen before scoring:
  - Early E = Anscombe counts 0–100ms (10×10ms summed)
  - Late  L = Anscombe counts 100–250ms (15×10ms summed)
  - Total N = E + L  (preserves activity)
  - Zero-sum timing contrast T = E - 0.4 N  (= 0.6E - 0.4L; sums to 0 over E,L weights)
  - Rate-only arm: nonlinear basis of totals [N, N^2_z, |N|_z] → width matched to timing channels
  - Timing arm: [N, N^2_z, |N|_z, T] then PCA/whitening to same effective rank budget

Fold-1 = confirmation partition relative to F0 C selection.
Bank / soft-MBR / OCF frozen. Report R@20 separately.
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

OUT = ROOT / "runs" / "d5c_corrected_timing_f1"
CUBE = ROOT / ".cache_tmp" / "d5c_corrected_raw_cubes"  # raw Anscombe E/L (no per-arm z-score)
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
BIN_MS = 10
FOLD = 1
EXPECTED = {"S2": 2408, "S3": 7224}
PROMOTE_DELTA = 0.50
CTRL_DELTA = 0.30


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
    """Raw Anscombe early/late/full sums — no per-arm z-score so N=E+L exactly."""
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
    e = cube[:, :, :10].sum(-1).astype(np.float32)
    la = cube[:, :, 10:25].sum(-1).astype(np.float32)
    full = cube.sum(-1).astype(np.float32)
    np.savez_compressed(p, early=e, late=la, full=full)
    return e, la, full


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


def zcols(X):
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((X - mu) / sd).astype(np.float32)


def nonlinear_rate_basis(N):
    """Prespecified nonlinear basis of totals for rate-only width match."""
    Nz = zcols(N)
    N2 = zcols(N * N)
    Na = zcols(np.abs(N))
    return np.concatenate([Nz, N2, Na], 1)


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


def paired_delta_ci(a, b, n_boot=400, seed=0):
    """Mean(a-b) with one-sided 95% lower bound via bootstrap (glyph-level if passed)."""
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, np.float64)
    n = len(d)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        means[i] = d[idx].mean()
    return float(d.mean()), float(np.quantile(means, 0.05))


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "codex_review": "02",
                "decision_context": "HOLD until corrected timing clears gates",
                "fold": FOLD,
                "features": {
                    "N": "E+L total activity",
                    "T": "E - 0.4*N zero-sum timing",
                    "rate_only": "[z(N), z(N^2), z(|N|)]",
                    "timing": "[z(N), z(N^2), z(|N|), z(T)]",
                },
                "gates": {
                    "delta_vs_base": PROMOTE_DELTA,
                    "delta_vs_rate": CTRL_DELTA,
                    "per_mouse_S2": True,
                },
                "label": "LOCAL_CV_not_LB",
                "s3": "within-session hold-one-repeat (task-matched)",
            },
            indent=2,
        )
    )
    device = torch.device("cpu")
    log("D5c corrected timing Fold-1 (Codex next action)")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=device)
    Gfeat = np.asarray(Gfeat, np.float32)
    proto = build_fold_protocol(root, fold=FOLD)
    log(f"heldout_session={proto['heldout_session']} train={proto['train_sessions']}")

    # Assert S3 fit/held trial disjointness on a sample
    s3_check = []
    for it in proto["val_s3"][:20]:
        held_ids = {(m.block_key, m.sample_index) for m in it["members"]}
        s3_check.append(len(held_ids) == 1)
    assert all(s3_check), "Val-S3 members should be single held-out trials"

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} ===")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        early, late, full, rg = {}, {}, {}, {}
        for key, block in proto["blocks"].items():
            if not key.startswith(mouse + "/"):
                continue
            e, la, fu = load_early_late(key, block)
            early[key], late[key], full[key] = e, la, fu
            rg[key] = rank_gauss_block(load_raw(key, block))
            # Verify N≈E+L on cached cubes (activity preserved)
            err = np.max(np.abs(fu - (e + la)))
            log(f"  cache {key} U={e.shape[1]} max|N-(E+L)|={err:.3e}")

        # Build rate and timing feature caches per block (fit-normalization applied later via whitening)
        rate, timing = {}, {}
        for k in early:
            E, L = early[k], late[k]
            N = E + L
            T = E - 0.4 * N
            rb = nonlinear_rate_basis(N)
            rate[k] = rb
            timing[k] = np.concatenate([rb, zcols(T)], 1)
            assert rate[k].shape[1] + early[k].shape[1] == timing[k].shape[1]

        Xr, yr = explode_cache(rate, fit)
        Xt, yt = explode_cache(timing, fit)
        assert np.array_equal(yr, yt)
        log(f"  feat_dim rate={Xr.shape[1]} timing={Xt.shape[1]} (matched channels + T)")

        # Effective rank check (train)
        def eff_rank(X, tol=1e-3):
            Xc = X - X.mean(0, keepdims=True)
            s = np.linalg.svd(Xc, compute_uv=False)
            s = s / (s[0] + 1e-12)
            return int(np.sum(s > tol))

        er_r, er_t = eff_rank(Xr), eff_rank(Xt)
        log(f"  effective_rank rate={er_r} timing={er_t}")

        pca_dim = min(256, Xr.shape[1], Xt.shape[1])
        st_r = fit_whitened_centroids(Xr, yr, pca_dim=pca_dim)
        st_t = fit_whitened_centroids(Xt, yt, pca_dim=pca_dim)
        Xrg, y_rg, _ = explode(rg, fit)
        st_rg = fit_whitened_centroids(Xrg, y_rg, pca_dim=256)

        m_r, classes, p_r = train_residual_adapter(
            embed_whitened(st_r, Xr), yr, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        m_t, _, p_t = train_residual_adapter(
            embed_whitened(st_t, Xt), yt, Gfeat, device=device, epochs=EPOCHS, seed=SEED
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
            yv = np.array([int(it["target"]) for it in items], np.int64)
            # Disjointness: Val-S3 held trial not in fit members for same mst
            if tname == "S3":
                fit_ids = {(m.block_key, m.sample_index) for it in fit for m in it["members"]}
                held_ids = {(m.block_key, m.sample_index) for it in items for m in it["members"]}
                assert fit_ids.isdisjoint(held_ids), "S3 leakage: held trial in fit"

            Xrv = np.stack([pool_members(rg, it, huber=huber) for it in items]).astype(np.float32)
            Xrate = np.stack([pool_members(rate, it, huber=huber) for it in items]).astype(np.float32)
            Xtime = np.stack([pool_members(timing, it, huber=huber) for it in items]).astype(np.float32)

            def pack(st, model, proto_t, X):
                Z = embed_whitened(st, X)
                L = blend([adapter_logits(model, Z, proto_t, device), Z @ st["centroids_n"].T], (0.7, 0.3))
                Zi = prepare_Zi(L)
                pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
                # per-example OCF for paired CI on S2
                ocf_vec = eval_ocf_closed_bank(pred, yv, bin_pics, memo, n_workers=1)
                return float(np.mean(ocf_vec)), ocf_vec.astype(np.float64), rank_stats(Zi, yv, classes)

            o_base, v_base, r_base = pack(st_rg, m_rg, p_rg, Xrv)
            o_rate, v_rate, r_rate = pack(st_r, m_r, p_r, Xrate)
            o_time, v_time, r_time = pack(st_t, m_t, p_t, Xtime)

            d_tb, lb_tb = paired_delta_ci(v_time, v_base, seed=SEED + hash(mouse + tname) % 1000)
            d_tr, lb_tr = paired_delta_ci(v_time, v_rate, seed=SEED + 17 + hash(mouse + tname) % 1000)

            row = {
                "slot": f"{tname}/{mouse}",
                "n": int(n_exp),
                "multiscale_base": o_base,
                "rate_only": o_rate,
                "timing": o_time,
                "delta_vs_base": o_time - o_base,
                "delta_vs_rate": o_time - o_rate,
                "paired_mean_vs_base": d_tb,
                "paired_lb95_vs_base": lb_tb,
                "paired_mean_vs_rate": d_tr,
                "paired_lb95_vs_rate": lb_tr,
                "R20_base": r_base["recall_at_20"],
                "R20_rate": r_rate["recall_at_20"],
                "R20_timing": r_time["recall_at_20"],
                "feat_dim_rate": int(Xr.shape[1]),
                "feat_dim_timing": int(Xt.shape[1]),
                "eff_rank_rate": er_r,
                "eff_rank_timing": er_t,
            }
            rows.append(row)
            log(
                f"  {tname}/{mouse} base={o_base:.3f} rate={o_rate:.3f} time={o_time:.3f} "
                f"Δb={row['delta_vs_base']:+.3f} Δr={row['delta_vs_rate']:+.3f} "
                f"lb95_r={lb_tr:+.3f} R@20 {r_base['recall_at_20']:.3f}→{r_time['recall_at_20']:.3f}"
            )
        memo.save()

    promote = {"S2": True, "S3": True}
    for tname in ("S2", "S3"):
        for mouse in ("mice1", "mice2"):
            r = next(x for x in rows if x["slot"] == f"{tname}/{mouse}")
            if r["delta_vs_base"] < PROMOTE_DELTA or r["delta_vs_rate"] < CTRL_DELTA:
                promote[tname] = False
            if tname == "S2" and r["paired_lb95_vs_base"] <= 0:
                promote[tname] = False

    # Equal-task aggregate delta for S2-only splice projection: pooled S2 Δ / 3
    s2_deltas = [r["delta_vs_base"] for r in rows if r["slot"].startswith("S2/")]
    em_delta_proj = float(np.mean(s2_deltas) / 3.0)

    summary = {
        "exp": "d5c_corrected_timing_f1",
        "fold": FOLD,
        "codex_thread": "01a219cb-ce40-74c2-b8e5-f9d2cd9cb70e",
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "label": "LOCAL_CV",
        "verified_lb_unchanged": 24.32489,
        "rows": rows,
        "promote": promote,
        "em_delta_proj_s2_only": em_delta_proj,
        "stage_decision": "STAGED_LOCAL_CANDIDATE" if promote["S2"] else "HOLD",
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== D5c corrected timing Fold-1 ===")
    for r in rows:
        print(
            f"{r['slot']:12s} base={r['multiscale_base']:.2f} rate={r['rate_only']:.2f} "
            f"time={r['timing']:.2f} Δb={r['delta_vs_base']:+.3f} Δr={r['delta_vs_rate']:+.3f}"
        )
    print(f"promote={promote} stage={summary['stage_decision']} em_proj={em_delta_proj:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
