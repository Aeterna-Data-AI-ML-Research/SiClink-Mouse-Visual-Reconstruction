#!/usr/bin/env python3
"""Codex review_04: fuse_rc5∘SK vs fold-faithful exp10 multitrial∘SK on Val-S2.

Incumbent: exp10-style MT adapter + CZ + LDA → Sinkhorn(τ=0.5) → soft_mbr
Candidate: α=0.5 fuse(base, rc5) → Sinkhorn(τ=0.5) → soft_mbr
Same rows, bank, PNG-parity OCF. 2 folds × both mice × n=2408.
ALLOW_KAGGLE_SUBMIT=False. No packaging / no lock overwrite.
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

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, pool, soft_mbr
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import apply_vst, count_matrix, load_pictures, raised_cosine_basis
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

OUT = ROOT / "runs" / "d7_rc5sk_vs_exp10mt_s2_2fold"
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU_MBR, TOP_M, SEED = 0.25, 1.0, 32, 0  # soft_mbr τ=1 after Sinkhorn (exp10 package)
TAU_SK, N_SK, ALPHA = 0.5, 20, 0.5
N_REP, N_K4, N_K9 = 16, 3, 2
EPOCHS_CHAMP, EPOCHS_MT, EPOCHS = 8, 6, 8
N_S2 = 2408
FOLDS = (0, 1)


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


def sinkhorn_knopp(L, tau=TAU_SK, n_iters=N_SK):
    Lz = row_zscore(L)
    M = Lz / float(tau)
    M = M - M.max(axis=1, keepdims=True)
    P = np.exp(M, dtype=np.float64)
    for _ in range(n_iters):
        P /= P.sum(axis=1, keepdims=True).clip(1e-12)
        P /= P.sum(axis=0, keepdims=True).clip(1e-12)
    P /= P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def decode_sinkhorn(L, classes, S):
    P = sinkhorn_knopp(L)
    Zi = np.log(P + 1e-12).astype(np.float32)
    return soft_mbr(Zi, classes, S, tau=TAU_MBR, top_m=TOP_M, K=64)


def augment_rows(stack, classes, rng):
    C, R, D = stack.shape
    X1 = stack.reshape(C * R, D)
    y1 = np.repeat(classes, R)
    X4, y4 = [], []
    for gi in range(C):
        for _ in range(N_K4):
            pick = rng.choice(R, size=min(4, R), replace=False)
            X4.append(stack[gi, pick].mean(0))
            y4.append(classes[gi])
    X9, y9 = [], []
    for gi in range(C):
        for _ in range(N_K9):
            pick = rng.choice(R, size=min(8, R), replace=False)
            X9.append(stack[gi, pick].mean(0))
            y9.append(classes[gi])
    return (
        np.concatenate([X1, np.stack(X4), np.stack(X9)], 0),
        np.concatenate([y1, np.asarray(y4, np.int64), np.asarray(y9, np.int64)], 0),
    )


def _cube(block, bin_ms):
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    T = flat.shape[1] // block.n_units
    return flat.reshape(len(block), block.n_units, T)


def feat_rc5(block):
    cube = _cube(block, 5)
    win = cube[:, :, 4:44]
    B = raised_cosine_basis(win.shape[2], n_basis=8)
    proj = apply_vst(np.einsum("nut,tb->nub", win, B).reshape(len(block), -1), "anscombe")
    coarse = apply_vst(_cube(block, 40)[:, :, :6].reshape(len(block), -1), "anscombe")
    rate = win.mean(axis=(1, 2)).reshape(-1, 1)
    burst = win.max(axis=2).mean(axis=1).reshape(-1, 1)
    return np.concatenate([proj, coarse, rate, burst], 1).astype(np.float32)


def load_rc5(key, block):
    FEAT.mkdir(parents=True, exist_ok=True)
    p = FEAT / f"rc5__{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    X = feat_rc5(block)
    np.savez_compressed(p, X=X)
    return X.astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "codex_review": "04",
                "incumbent": "exp10_mt ∘ Sinkhorn τ=0.5 (fold-faithful train_fit)",
                "candidate": "fuse_rc5_a0.5 ∘ Sinkhorn τ=0.5",
                "gates": {"delta_T2": 0.30, "em": 0.10, "z": 2.5, "per_fold_pos": True},
                "label": "LOCAL_CV_not_LB",
            },
            indent=2,
        )
    )
    device = torch.device("cpu")
    log("D7 rc5∘SK vs exp10-MT∘SK Val-S2 2-fold")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    targets = np.asarray(targets, np.float32)

    rows = []
    ocf_inc_all, ocf_cand_all = [], []

    for fold in FOLDS:
        proto = build_fold_protocol(root, fold=fold)
        log(f"=== fold{fold} held={proto['heldout_session']} ===")
        for mouse in ("mice1", "mice2"):
            log(f"  --- {mouse} ---")
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            base_raw, rc5_raw = {}, {}
            for key, block in proto["blocks"].items():
                if not key.startswith(mouse + "/"):
                    continue
                base_raw[key] = load_raw(key, block)
                rc5_raw[key] = load_rc5(key, block)

            # RankGauss / softclip caches
            rg_b, cz_b, rg_r, cz_r = {}, {}, {}, {}
            for key, raw in base_raw.items():
                rg_b[key] = rank_gauss_block(raw)
                mu, sd = raw.mean(0), raw.std(0)
                sd = np.where(sd < 1e-6, 1.0, sd)
                cz_b[key] = soft_clip_np((raw - mu) / sd)
            for key, raw in rc5_raw.items():
                rg_r[key] = rank_gauss_block(raw)
                mu, sd = raw.mean(0), raw.std(0)
                sd = np.where(sd < 1e-6, 1.0, sd)
                cz_r[key] = soft_clip_np((raw - mu) / sd)

            Xrg, y, _ = explode(rg_b, fit)
            Xcz, _, _ = explode(cz_b, fit)
            classes = np.array(sorted(np.unique(y)), np.int64)
            st = fit_whitened_centroids(Xrg, y, pca_dim=256)
            st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)

            # --- exp10 MT arm ---
            model_cz, _, p_cz = train_residual_adapter(
                embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS_CHAMP // 2), seed=SEED
            )
            # build MT stack from train_fit members only
            by_g: dict[int, list] = {}
            for it in fit:
                for m in it["members"]:
                    by_g.setdefault(int(it["target"]), []).append(
                        (m.block_key, m.sample_index)
                    )
            D = Xrg.shape[1]
            stack = np.zeros((len(classes), N_REP, D), np.float32)
            g2i = {int(g): i for i, g in enumerate(classes)}
            for g, mems in by_g.items():
                gi = g2i[g]
                reps = [rg_b[k][i] for k, i in mems[:N_REP]]
                while len(reps) < N_REP:
                    reps.append(reps[len(reps) % max(len(reps), 1)])
                stack[gi] = np.stack(reps[:N_REP], 0)
            # glyphs with no train_fit members: shouldn't happen for closed-set
            rng = np.random.default_rng(SEED + fold)
            X_mt, y_mt = augment_rows(stack, classes, rng)
            model_mt, cls_mt, p_mt = train_residual_adapter(
                embed_whitened(st, X_mt), y_mt, targets, device=device, epochs=EPOCHS_MT, seed=SEED
            )
            assert np.array_equal(cls_mt, classes)

            # --- rc5 view ---
            Xrg_r, y_r, _ = explode(rg_r, fit)
            Xcz_r, _, _ = explode(cz_r, fit)
            assert np.array_equal(y, y_r)
            st_r = fit_whitened_centroids(Xrg_r, y_r, pca_dim=256)
            st_cz_r = fit_whitened_centroids(Xcz_r, y_r, pca_dim=256)
            model_rg_r, _, p_rg_r = train_residual_adapter(
                embed_whitened(st_r, Xrg_r), y_r, targets, device=device, epochs=EPOCHS, seed=SEED
            )
            model_cz_r, _, p_cz_r = train_residual_adapter(
                embed_whitened(st_cz_r, Xcz_r), y_r, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
            )

            items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
            assert len(items) == N_S2
            yt = np.array([int(it["target"]) for it in items], np.int64)

            # Val features (held session — RankGauss from block unlabeled marginal OK)
            Xr = np.stack([pool(rg_b, it, huber=True) for it in items]).astype(np.float32)
            Xc = np.stack([pool(cz_b, it, huber=True) for it in items]).astype(np.float32)
            Zw = embed_whitened(st, Xr)
            Zw_c = embed_whitened(st_cz, Xc)
            L_mt = blend(
                [
                    adapter_logits(model_mt, Zw, p_mt, device),
                    adapter_logits(model_cz, Zw_c, p_cz, device),
                    Zw @ st["centroids_n"].T,
                ],
                W_3VIEW,
            )

            Xrr = np.stack([pool(rg_r, it, huber=True) for it in items]).astype(np.float32)
            Xcr = np.stack([pool(cz_r, it, huber=True) for it in items]).astype(np.float32)
            Zwr = embed_whitened(st_r, Xrr)
            Zwcr = embed_whitened(st_cz_r, Xcr)
            L_rc5 = blend(
                [
                    adapter_logits(model_rg_r, Zwr, p_rg_r, device),
                    adapter_logits(model_cz_r, Zwcr, p_cz_r, device),
                    Zwr @ st_r["centroids_n"].T,
                ],
                W_3VIEW,
            )
            # base logits for fuse (non-MT residual on same whitened space)
            model_rg_b, _, p_rg_b = train_residual_adapter(
                embed_whitened(st, Xrg), y, targets, device=device, epochs=EPOCHS, seed=SEED
            )
            L_base = blend(
                [
                    adapter_logits(model_rg_b, Zw, p_rg_b, device),
                    adapter_logits(model_cz, Zw_c, p_cz, device),
                    Zw @ st["centroids_n"].T,
                ],
                W_3VIEW,
            )
            Zi_b = prepare_Zi(L_base)
            Zi_r = prepare_Zi(L_rc5)
            Zi_f = (1.0 - ALPHA) * Zi_b + ALPHA * Zi_r

            pred_inc = decode_sinkhorn(L_mt, classes, S)
            # candidate: Sinkhorn on fused prepared logits (match exp16: sinkhorn on Zi)
            P = sinkhorn_knopp(Zi_f)  # Zi_f already CSLS-prep; sinkhorn_knopp re-zscores — OK
            # Better: follow exp16 which does sinkhorn_knopp on Zi then argmax-style MBR via soft_mbr on log P
            pred_cand = soft_mbr(np.log(P + 1e-12).astype(np.float32), classes, S, tau=TAU_MBR, top_m=TOP_M, K=64)

            o_inc = eval_ocf_closed_bank(pred_inc, yt, bin_pics, memo, n_workers=1).astype(np.float64)
            o_cand = eval_ocf_closed_bank(pred_cand, yt, bin_pics, memo, n_workers=1).astype(np.float64)
            zinfo = paired_sample_bootstrap_z(o_cand, o_inc, n_boot=500, seed=SEED + fold)

            row = {
                "fold": fold,
                "mouse": mouse,
                "n": N_S2,
                "exp10mt_sk": float(o_inc.mean()),
                "rc5_sk": float(o_cand.mean()),
                "delta": float(o_cand.mean() - o_inc.mean()),
                "z": float(zinfo.get("z", zinfo.get("z_approx", 0.0))) if isinstance(zinfo, dict) else float(zinfo),
                "z_raw": zinfo if not isinstance(zinfo, dict) else zinfo,
            }
            # normalize z field
            if isinstance(zinfo, dict):
                row["z"] = float(zinfo.get("z", zinfo.get("z_stat", zinfo.get("z_approx", 0.0))))
            rows.append(row)
            ocf_inc_all.append(o_inc)
            ocf_cand_all.append(o_cand)
            log(
                f"  S2 f{fold}/{mouse} exp10mt={row['exp10mt_sk']:.3f} rc5sk={row['rc5_sk']:.3f} "
                f"Δ={row['delta']:+.3f} z={row['z']:.2f}"
            )
            memo.save()

    delta_t2 = float(np.mean([r["delta"] for r in rows]))
    em_delta = delta_t2 / 3.0
    per_fold = {f: float(np.mean([r["delta"] for r in rows if r["fold"] == f])) for f in FOLDS}
    mouse_d = {m: float(np.mean([r["delta"] for r in rows if r["mouse"] == m])) for m in ("mice1", "mice2")}
    # pooled z
    z_pool = paired_sample_bootstrap_z(
        np.concatenate(ocf_cand_all), np.concatenate(ocf_inc_all), n_boot=500, seed=1
    )
    z_val = float(z_pool.get("z", z_pool.get("z_stat", z_pool.get("z_approx", 0.0)))) if isinstance(z_pool, dict) else float(z_pool)

    gates = {
        "delta_T2_ge_0.30": delta_t2 >= 0.30,
        "em_ge_0.10": em_delta >= 0.10,
        "z_ge_2.5": z_val >= 2.5,
        "per_fold_positive": all(v > 0 for v in per_fold.values()),
        "no_mouse_regression": all(v >= 0 for v in mouse_d.values()),
    }
    promote = all(gates.values())
    summary = {
        "exp": "d7_rc5sk_vs_exp10mt_s2_2fold",
        "codex_thread": "01a21a44-b6d0-7a03-bbd3-7c4a4b87adab",
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "label": "LOCAL_CV",
        "verified_lb_unchanged": 24.32489,
        "rows": rows,
        "delta_T2": delta_t2,
        "em_delta_proj": em_delta,
        "per_fold_delta": per_fold,
        "mouse_delta": mouse_d,
        "pooled_z": z_val,
        "gates": gates,
        "promote": promote,
        "stage_decision": "STAGED_LOCAL_CANDIDATE" if promote else "HOLD",
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== D7 rc5∘SK vs exp10-MT∘SK ===")
    for r in rows:
        print(f"f{r['fold']}/{r['mouse']} Δ={r['delta']:+.3f} mt={r['exp10mt_sk']:.2f} rc5={r['rc5_sk']:.2f} z={r['z']:.2f}")
    print(f"ΔT2={delta_t2:+.3f} em={em_delta:+.3f} z={z_val:.2f} → {summary['stage_decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
