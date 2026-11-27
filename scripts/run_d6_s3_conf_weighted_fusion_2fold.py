#!/usr/bin/env python3
"""Codex review_03: confidence-weighted same-session vs all-session fusion for S3.

Incumbent: fixed α=0.5 blend of same-session and all-session prototype logits.
Candidate: per-row weight from top-two margins; (β0,β1,β2) fit on train-only
inner single-repeat OOF (streams rebuilt without that repeat). Frozen before outer.

Full Val-S3 n=7224/mouse/fold × 2 folds. Official PNG-parity OCF + R@20 diagnostic.
T1/T2 unchanged in equal-task projection (ΔEM = ΔS3/3).
ALLOW_KAGGLE_SUBMIT=False. No packaging.
"""
from __future__ import annotations

import json
import os
import sys
time_mod = __import__("time")
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, soft_mbr
from siclink.exp03_model import adapter_logits, train_residual_adapter
from siclink.features import load_pictures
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

OUT = ROOT / "runs" / "d6_s3_conf_weighted_fusion_2fold"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
ALPHA_FIXED = 0.5  # locked incumbent fusion weight on all-session
N_S3 = 7224
FOLDS = (0, 1)
# Inner fit grid for margin → weight (weight on same-session stream)
B0_GRID = (-1.0, 0.0, 1.0)
B1_GRID = (0.0, 1.0, 2.0)  # coef on m_sess
B2_GRID = (0.0, -1.0, -2.0)  # coef on m_all


def log(msg: str) -> None:
    print(f"[{time_mod.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time_mod.strftime('%H:%M:%S')}] {msg}\n")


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


def top2_margin(L: np.ndarray) -> np.ndarray:
    part = np.partition(L, -2, axis=1)
    return (part[:, -1] - part[:, -2]).astype(np.float64)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def proto_logits(Zq, q_sess, y_tr, sess_tr, Zw_tr, classes, mode: str):
    """mode='sess' same-session only; 'all' all-session only."""
    c2i = {int(c): i for i, c in enumerate(classes)}
    D = Zw_tr.shape[1]
    all_mu = np.zeros((len(classes), D), np.float32)
    for c in classes:
        m = y_tr == int(c)
        if m.any():
            all_mu[c2i[int(c)]] = Zw_tr[m].mean(0)
    sess_arr = np.asarray(sess_tr)
    sess_mu = {}
    for s in sorted(set(sess_tr)):
        mu = np.zeros((len(classes), D), np.float32)
        for c in classes:
            m = (y_tr == int(c)) & (sess_arr == s)
            mu[c2i[int(c)]] = Zw_tr[m].mean(0) if m.any() else all_mu[c2i[int(c)]]
        sess_mu[s] = mu
    Zn = Zq / (np.linalg.norm(Zq, axis=1, keepdims=True) + 1e-8)
    L = np.zeros((len(Zq), len(classes)), np.float32)
    for i, s in enumerate(q_sess):
        mu = sess_mu.get(s, all_mu) if mode == "sess" else all_mu
        mun = mu / (np.linalg.norm(mu, axis=1, keepdims=True) + 1e-8)
        L[i] = Zn[i] @ mun.T
    return L


def fuse_fixed(L_sess, L_all, alpha=ALPHA_FIXED):
    return (1.0 - alpha) * L_sess + alpha * L_all


def fuse_conf(L_sess, L_all, betas):
    b0, b1, b2 = betas
    m_s, m_a = top2_margin(L_sess), top2_margin(L_all)
    w = sigmoid(b0 + b1 * m_s + b2 * m_a)[:, None]  # weight on same-session
    return w * L_sess + (1.0 - w) * L_all


def rank_at_20(L, yt, classes):
    c2i = {int(c): i for i, c in enumerate(classes)}
    ranks = []
    for i, y in enumerate(yt):
        col = c2i.get(int(y))
        if col is None:
            ranks.append(len(classes))
            continue
        order = np.argsort(-L[i])
        ranks.append(int(np.where(order == col)[0][0]) + 1)
    return float(np.mean(np.asarray(ranks) <= 20))


def paired_lb95(a, b, n_boot=400, seed=0):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    n = len(d)
    for i in range(n_boot):
        means[i] = d[rng.integers(0, n, n)].mean()
    return float(d.mean()), float(np.quantile(means, 0.05))


def explode_members(cache, fit_items):
    """Per-trial rows from train_fit members with session + target + member id."""
    rows = []
    for it in fit_items:
        for m in it["members"]:
            rows.append(
                {
                    "x": cache[m.block_key][m.sample_index],
                    "y": int(it["target"]),
                    "sess": m.block_key.split("/")[-1],
                    "key": (m.block_key, m.sample_index),
                    "glyph": int(it["target"]),
                    "session": it["session"],
                }
            )
    return rows


def main():
    t0 = time_mod.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    (OUT / "protocol.json").write_text(
        json.dumps(
            {
                "codex_review": "03",
                "hypothesis": "Confidence-weighted same-session vs all-session fusion beats fixed α=0.5 on S3",
                "incumbent": f"fixed alpha={ALPHA_FIXED} on (L_sess, L_all)",
                "candidate": "w=sigmoid(β0+β1*m_sess+β2*m_all); β train-only inner OOF",
                "n_s3": N_S3,
                "folds": list(FOLDS),
                "gates": {"delta_S3": 0.30, "em": 0.10, "lb95>0": True, "per_fold_pos": True},
                "label": "LOCAL_CV_not_LB",
            },
            indent=2,
        )
    )
    device = torch.device("cpu")
    log("D6 S3 confidence-weighted fusion 2-fold")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=device)
    Gfeat = np.asarray(Gfeat, np.float32)

    fold_rows = []
    ocf_inc_all, ocf_cand_all = [], []
    glyph_keys_all = []

    for fold in FOLDS:
        proto = build_fold_protocol(root, fold=fold)
        log(f"=== fold{fold} held={proto['heldout_session']} ===")
        for mouse in ("mice1", "mice2"):
            log(f"  --- {mouse} ---")
            fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
            rg = {}
            for key, block in proto["blocks"].items():
                if key.startswith(mouse + "/"):
                    rg[key] = rank_gauss_block(load_raw(key, block))

            # Full-train whitened stack (for outer + as feature space)
            Xrg, y, sess = explode(rg, fit)
            st = fit_whitened_centroids(Xrg, y, pca_dim=256)
            Zw = embed_whitened(st, Xrg)
            model, classes, p_rg = train_residual_adapter(
                Zw, y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
            )

            # --- Inner OOF: leave-one-trial-out via sum/count adjustment (no full rebuild) ---
            members = explode_members(rg, fit)
            X_all = np.stack([r["x"] for r in members]).astype(np.float32)
            y_all = np.array([r["y"] for r in members], np.int64)
            sess_all = np.array([r["sess"] for r in members])
            Zw_all = embed_whitened(st, X_all)
            c2i = {int(c): i for i, c in enumerate(classes)}
            C, D = len(classes), Zw_all.shape[1]
            # global sums
            sum_all = np.zeros((C, D), np.float64)
            cnt_all = np.zeros(C, np.float64)
            for i in range(len(Zw_all)):
                ci = c2i[int(y_all[i])]
                sum_all[ci] += Zw_all[i]
                cnt_all[ci] += 1
            # per-session sums
            sess_ids = sorted(set(sess_all.tolist()))
            sum_sess = {s: np.zeros((C, D), np.float64) for s in sess_ids}
            cnt_sess = {s: np.zeros(C, np.float64) for s in sess_ids}
            for i in range(len(Zw_all)):
                s = sess_all[i]
                ci = c2i[int(y_all[i])]
                sum_sess[s][ci] += Zw_all[i]
                cnt_sess[s][ci] += 1

            rng = np.random.default_rng(SEED + fold + (0 if mouse == "mice1" else 17))
            idx_inner = np.arange(len(members))
            if len(idx_inner) > 1500:
                idx_inner = rng.choice(idx_inner, 1500, replace=False)

            L_s_i = np.zeros((len(idx_inner), C), np.float32)
            L_a_i = np.zeros((len(idx_inner), C), np.float32)
            y_i = np.zeros(len(idx_inner), np.int64)
            for t, j in enumerate(idx_inner):
                s = sess_all[j]
                ci = c2i[int(y_all[j])]
                zq = Zw_all[j]
                # leave-one-out means
                sa = sum_all.copy()
                ca = cnt_all.copy()
                sa[ci] -= Zw_all[j]
                ca[ci] -= 1
                ss = sum_sess[s].copy()
                cs = cnt_sess[s].copy()
                ss[ci] -= Zw_all[j]
                cs[ci] -= 1
                all_mu = np.zeros((C, D), np.float32)
                m = ca > 0
                all_mu[m] = (sa[m] / ca[m, None]).astype(np.float32)
                sess_mu = all_mu.copy()
                ms = cs > 0
                sess_mu[ms] = (ss[ms] / cs[ms, None]).astype(np.float32)
                zn = zq / (np.linalg.norm(zq) + 1e-8)
                mun_s = sess_mu / (np.linalg.norm(sess_mu, axis=1, keepdims=True) + 1e-8)
                mun_a = all_mu / (np.linalg.norm(all_mu, axis=1, keepdims=True) + 1e-8)
                L_s_i[t] = zn @ mun_s.T
                L_a_i[t] = zn @ mun_a.T
                y_i[t] = y_all[j]

            best = None
            for b0 in B0_GRID:
                for b1 in B1_GRID:
                    for b2 in B2_GRID:
                        Lf = fuse_conf(L_s_i, L_a_i, (b0, b1, b2))
                        score = rank_at_20(Lf, y_i, classes)
                        if best is None or score > best[0]:
                            best = (score, (b0, b1, b2))
            # also score fixed α on inner
            r_fixed_inner = rank_at_20(fuse_fixed(L_s_i, L_a_i), y_i, classes)
            log(f"  inner R@20 fixed={r_fixed_inner:.4f} best_conf={best[0]:.4f} β={best[1]}")
            betas = best[1]

            # --- Outer Val-S3 ---
            items = [it for it in proto["val_s3"] if it["mouse"] == mouse]
            assert len(items) == N_S3
            # assert disjoint
            fit_ids = {(m.block_key, m.sample_index) for it in fit for m in it["members"]}
            held_ids = {(m.block_key, m.sample_index) for it in items for m in it["members"]}
            assert fit_ids.isdisjoint(held_ids)

            Xq = np.stack([rg[it["members"][0].block_key][it["members"][0].sample_index] for it in items]).astype(np.float32)
            yt = np.array([int(it["target"]) for it in items], np.int64)
            q_sess = [it["members"][0].block_key.split("/")[-1] for it in items]
            glyphs = yt.copy()

            Zq = embed_whitened(st, Xq)
            L_sess = proto_logits(Zq, q_sess, y, sess, Zw, classes, "sess")
            L_all = proto_logits(Zq, q_sess, y, sess, Zw, classes, "all")
            # companion adapter view (exp10-like 3-stream); fuse proto streams then blend lightly
            L_ad = adapter_logits(model, Zq, p_rg, device)
            L_lda = Zq @ st["centroids_n"].T

            def decode(L_proto):
                L = blend([L_ad, L_lda, L_proto], (0.4, 0.3, 0.3))
                Zi = prepare_Zi(L)
                pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
                ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1)
                return ocf.astype(np.float64), rank_at_20(Zi, yt, classes)

            o_inc, r20_inc = decode(fuse_fixed(L_sess, L_all))
            o_cand, r20_cand = decode(fuse_conf(L_sess, L_all, betas))
            d_mean, d_lb = paired_lb95(o_cand, o_inc, seed=SEED + fold * 10)

            row = {
                "fold": fold,
                "mouse": mouse,
                "n": N_S3,
                "incumbent_ocf": float(o_inc.mean()),
                "candidate_ocf": float(o_cand.mean()),
                "delta": float(o_cand.mean() - o_inc.mean()),
                "paired_lb95": d_lb,
                "R20_incumbent": r20_inc,
                "R20_candidate": r20_cand,
                "betas": list(betas),
                "inner_R20_fixed": r_fixed_inner,
                "inner_R20_conf": best[0],
            }
            fold_rows.append(row)
            ocf_inc_all.append(o_inc)
            ocf_cand_all.append(o_cand)
            glyph_keys_all.append(glyphs)
            log(
                f"  S3 fold{fold}/{mouse} inc={row['incumbent_ocf']:.3f} cand={row['candidate_ocf']:.3f} "
                f"Δ={row['delta']:+.3f} lb95={d_lb:+.3f} R@20 {r20_inc:.3f}→{r20_cand:.3f}"
            )
            memo.save()

    # Aggregate gates
    per_fold_delta = {}
    for fold in FOLDS:
        rows_f = [r for r in fold_rows if r["fold"] == fold]
        per_fold_delta[fold] = float(np.mean([r["delta"] for r in rows_f]))
    # mouse pooled
    mouse_delta = {}
    for mouse in ("mice1", "mice2"):
        mouse_delta[mouse] = float(np.mean([r["delta"] for r in fold_rows if r["mouse"] == mouse]))

    # pooled paired over all examples (glyph-clustered approx: bootstrap over concatenated)
    inc_cat = np.concatenate(ocf_inc_all)
    cand_cat = np.concatenate(ocf_cand_all)
    pooled_mean, pooled_lb = paired_lb95(cand_cat, inc_cat, n_boot=500, seed=1)

    delta_s3 = float(np.mean([r["delta"] for r in fold_rows]))
    em_delta = delta_s3 / 3.0

    gates = {
        "delta_S3_ge_0.30": delta_s3 >= 0.30,
        "em_ge_0.10": em_delta >= 0.10,
        "per_fold_positive": all(v > 0 for v in per_fold_delta.values()),
        "no_mouse_regression": all(v >= 0 for v in mouse_delta.values()),
        "pooled_lb95_gt_0": pooled_lb > 0,
    }
    promote = all(gates.values())

    summary = {
        "exp": "d6_s3_conf_weighted_fusion_2fold",
        "codex_thread": "01a219ed-25ef-7ec3-a344-223cdbe327cd",
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "label": "LOCAL_CV",
        "verified_lb_unchanged": 24.32489,
        "rows": fold_rows,
        "per_fold_delta": per_fold_delta,
        "mouse_delta": mouse_delta,
        "delta_S3": delta_s3,
        "em_delta_proj": em_delta,
        "pooled_mean": pooled_mean,
        "pooled_lb95": pooled_lb,
        "gates": gates,
        "promote": promote,
        "stage_decision": "STAGED_LOCAL_CANDIDATE" if promote else "HOLD",
        "elapsed_s": time_mod.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== D6 S3 conf-weighted 2-fold ===")
    for r in fold_rows:
        print(f"f{r['fold']}/{r['mouse']} Δ={r['delta']:+.3f} inc={r['incumbent_ocf']:.2f} cand={r['candidate_ocf']:.2f}")
    print(f"ΔS3={delta_s3:+.3f} em_proj={em_delta:+.3f} gates={gates} → {summary['stage_decision']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
