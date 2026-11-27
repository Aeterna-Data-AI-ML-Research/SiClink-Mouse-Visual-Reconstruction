#!/usr/bin/env python3
"""Exp17 (Codex score-climb #1): T2 Sinkhorn MBR rank support from P vs Zi.

Comparator = PIN0 packager sinkhorn_mbr: top32/cand64 from fused logits Zi.
Candidate  = same P, but top32/cand64 from Sinkhorn posterior P.
Same fitted models/logits; decoder-only. 2 folds × both mice Val-S2 n=2408.
ALLOW_KAGGLE_SUBMIT=False. CPU. No packaging / no submit.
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

from siclink.autoresearch.closed_set_cv import CACHE, blend, explode, load_raw, pool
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

OUT = ROOT / "runs" / "exp17_t2_sk_rank_support"
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
PIN0_SHA = "a01c8923d7f6bf2c9ff15ab68722426f6eced47ef73bb95f0f8db92399907ff5"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TOP_M, K_ACT, SEED = 0.25, 32, 64, 0
TAU_SK, N_SK, ALPHA, EPOCHS = 0.5, 20, 0.5, 8
N_S2, N_S1, N_S3 = 2408, 340, 7224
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
    """Match PIN0 packager (package_exp16_rc5_sk_s2.sinkhorn_knopp)."""
    log_p = L / max(tau, 1e-6)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    P = np.exp(log_p)
    P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    for _ in range(n_iters):
        P = P / P.sum(axis=0, keepdims=True).clip(1e-12)
        P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def mbr_from_support(P, classes, S, support_scores):
    """Expected-OCF MBR with posterior top_m and action K taken from support_scores."""
    classes = np.asarray(classes, np.int64)
    N, C = P.shape
    top_m = min(TOP_M, C)
    k = min(K_ACT, C)
    top = np.argpartition(-support_scores, top_m - 1, axis=1)[:, :top_m]
    cand = np.argpartition(-support_scores, k - 1, axis=1)[:, :k]
    pred = np.empty(N, np.int64)
    rows = np.arange(N)[:, None]
    post = P[rows, top]
    post = post / post.sum(1, keepdims=True).clip(1e-8)
    for i in range(N):
        t_ids, c_ids = classes[top[i]], classes[cand[i]]
        exp_s = S[np.ix_(c_ids, t_ids)] @ post[i]
        pred[i] = int(c_ids[int(np.argmax(exp_s))])
    return pred, top, cand, post


def sinkhorn_mbr_zi(Zi, classes, S):
    """PIN0 comparator: support from Zi, weights from P."""
    P = sinkhorn_knopp(Zi)
    pred, top, cand, post = mbr_from_support(P, classes, S, Zi)
    return pred, P, top, cand, post


def sinkhorn_mbr_p(Zi, classes, S):
    """Candidate: support from P, weights from P."""
    P = sinkhorn_knopp(Zi)
    pred, top, cand, post = mbr_from_support(P, classes, S, P)
    return pred, P, top, cand, post


def _cube(block, bin_ms):
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    return flat.reshape(len(block), block.n_units, flat.shape[1] // block.n_units)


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
    return X


def build_view_pack(feat_cache, fit_items, targets, device):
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
    model_rg, classes, p_rg = train_residual_adapter(
        embed_whitened(st, Xrg), y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
    )
    return dict(
        rg=rg, cz=cz, st=st, st_cz=st_cz,
        model_rg=model_rg, model_cz=model_cz, p_rg=p_rg, p_cz=p_cz, classes=classes,
    )


def logits_for(pack, items, device):
    Xr = np.stack([pool(pack["rg"], it, huber=True) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=True) for it in items]).astype(np.float32)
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


def diagnostics(Zi, P, yt, classes, top_zi, cand_zi, top_p, cand_p, pred_zi, pred_p):
    rows = np.arange(len(Zi))[:, None]
    # mass of P outside Zi-top32
    mass_in = P[rows, top_zi].sum(1)
    mass_out = 1.0 - mass_in
    # target enter/leave top64
    cls_to_i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([cls_to_i[int(t)] for t in yt], np.int64)
    in_zi = np.array([yi[i] in set(cand_zi[i].tolist()) for i in range(len(yi))])
    in_p = np.array([yi[i] in set(cand_p[i].tolist()) for i in range(len(yi))])
    return {
        "p_mass_outside_zi_top32_mean": float(mass_out.mean()),
        "target_in_zi_top64": float(in_zi.mean()),
        "target_in_p_top64": float(in_p.mean()),
        "target_enter_p": float((~in_zi & in_p).mean()),
        "target_leave_p": float((in_zi & ~in_p).mean()),
        "pred_changed_frac": float((pred_zi != pred_p).mean()),
    }


def run_slot(fold, mouse, root, bin_pics, S, memo, targets, device):
    proto = build_fold_protocol(root, fold=fold)
    # assert protocol sizes for this mouse
    n1 = sum(1 for it in proto["val_s1"] if it["mouse"] == mouse)
    n2 = sum(1 for it in proto["val_s2"] if it["mouse"] == mouse)
    n3 = sum(1 for it in proto["val_s3"] if it["mouse"] == mouse)
    assert (n1, n2, n3) == (N_S1, N_S2, N_S3), ((n1, n2, n3), mouse, fold)

    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
    assert len(items) == N_S2
    yt = np.array([int(it["target"]) for it in items], np.int64)

    base_raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    rc5_raw = {k: load_rc5(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    pb = build_view_pack(base_raw, fit, targets, device)
    pr = build_view_pack(rc5_raw, fit, targets, device)
    classes = pb["classes"]

    Zi_b = prepare_Zi(logits_for(pb, items, device))
    Zi_r = prepare_Zi(logits_for(pr, items, device))
    Zi_f = (1.0 - ALPHA) * Zi_b + ALPHA * Zi_r

    pred_zi, P, top_zi, cand_zi, _ = sinkhorn_mbr_zi(Zi_f, classes, S)
    pred_p, _, top_p, cand_p, _ = sinkhorn_mbr_p(Zi_f, classes, S)

    o_zi = eval_ocf_closed_bank(pred_zi, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    o_p = eval_ocf_closed_bank(pred_p, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    diag = diagnostics(Zi_f, P, yt, classes, top_zi, cand_zi, top_p, cand_p, pred_zi, pred_p)
    changed = pred_zi != pred_p
    delta_changed = float((o_p[changed] - o_zi[changed]).mean()) if changed.any() else 0.0
    zinfo = paired_sample_bootstrap_z(o_p, o_zi, n_boot=500, seed=SEED + fold * 17)
    row = {
        "fold": fold,
        "mouse": mouse,
        "n": N_S2,
        "pin0_ocf": float(o_zi.mean()),
        "cand_ocf": float(o_p.mean()),
        "delta": float(o_p.mean() - o_zi.mean()),
        "z_cell": float(zinfo["z"]),
        "ci95": zinfo["ci95"],
        "delta_on_changed": delta_changed,
        "diagnostics": diag,
    }
    slot_dir = OUT / "slots" / f"f{fold}_{mouse}"
    slot_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        slot_dir / "paired_scores.npz",
        o_pin0=o_zi, o_cand=o_p, yt=yt, pred_pin0=pred_zi, pred_cand=pred_p,
    )
    return row


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = torch.device("cpu")
    log("Exp17 T2 SK rank-support from P vs Zi (PIN0 comparator)")

    protocol = {
        "exp": "exp17_t2_sk_rank_support",
        "alpha": ALPHA,
        "tau_sk": TAU_SK,
        "n_sk": N_SK,
        "top_m": TOP_M,
        "K": K_ACT,
        "comparator": "sinkhorn_mbr_support_from_Zi (PIN0)",
        "candidate": "sinkhorn_mbr_support_from_P",
        "pin0_sha": PIN0_SHA,
        "pin0_lb": 24.86483,
        "folds": list(FOLDS),
        "allow_kaggle_submit": False,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2))

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo_path = ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz"
    if not memo_path.exists():
        memo_path = CACHE / "exact_pair_ocf_memo.npz"
    memo = ExactPairOCFMemo(memo_path)
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)
    targets = np.asarray(targets, np.float32)

    rows = []
    for fold in FOLDS:
        for mouse in ("mice1", "mice2"):
            log(f"=== f{fold}_{mouse} ===")
            row = run_slot(fold, mouse, root, bin_pics, S, memo, targets, device)
            log(
                f"  pin0={row['pin0_ocf']:.3f} cand={row['cand_ocf']:.3f} "
                f"Δ={row['delta']:+.3f} changed={row['diagnostics']['pred_changed_frac']:.3f} "
                f"mass_out={row['diagnostics']['p_mass_outside_zi_top32_mean']:.3f}"
            )
            rows.append(row)
            memo.save()
            # early stop per Codex: Fold-0 mouse regress or fold pooled nonpositive
            if fold == 0 and row["delta"] < 0:
                log("EARLY_STOP: Fold-0 mouse cell regresses")
                break
        else:
            # completed both mice this fold
            fold_d = float(np.mean([r["delta"] for r in rows if r["fold"] == fold]))
            if fold == 0 and fold_d <= 0:
                log(f"EARLY_STOP: Fold-0 pooled delta={fold_d:+.3f} ≤ 0")
                break
            continue
        break

    o_p = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_cand"] for r in rows])
    o_z = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_pin0"] for r in rows])
    yt_all = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["yt"] for r in rows])
    z_pool = paired_sample_bootstrap_z(o_p, o_z, n_boot=500, seed=1)

    delta = float(np.mean([r["delta"] for r in rows]))
    per_fold = {f: float(np.mean([r["delta"] for r in rows if r["fold"] == f])) for f in sorted({r["fold"] for r in rows})}
    mouse_d = {m: float(np.mean([r["delta"] for r in rows if r["mouse"] == m])) for m in ("mice1", "mice2") if any(r["mouse"] == m for r in rows)}
    cell_ok = all(r["delta"] >= 0 for r in rows)
    full = len(rows) == 4
    gates = {
        "delta_T2_ge_0.30": delta >= 0.30,
        "em_ge_0.10": (delta / 3.0) >= 0.10,
        "z_ge_2.5": z_pool["z"] >= 2.5,
        "per_fold_positive": all(v > 0 for v in per_fold.values()) if per_fold else False,
        "no_mouse_regression": all(v >= 0 for v in mouse_d.values()) if mouse_d else False,
        "each_fold_mouse_nonneg": cell_ok,
        "full_2fold_both_mice": full,
    }
    promote = full and all(gates.values())
    summary = {
        "exp": "exp17_t2_sk_rank_support",
        "codex_thread": "01a21bc1-2a08-75f1-9dff-23f8e1184bf7",
        "pin0_sha": PIN0_SHA,
        "pin0_lb": 24.86483,
        "rows": rows,
        "delta_T2": delta,
        "em_delta_proj": delta / 3.0,
        "per_fold_delta": per_fold,
        "mouse_delta": mouse_d,
        "pooled_z": float(z_pool["z"]),
        "gates": gates,
        "promote": promote,
        "verdict": "PIN_LOCAL" if promote else "KILL",
        "allow_kaggle_submit": False,
        "followup_if_fail": "exp17b_soft_column_balance P/=col**0.5 vs PIN0",
        "elapsed_s": time.perf_counter() - t0,
        "n_paired": int(len(o_p)),
        "glyph_ids_for_boot_note": "paired_sample_bootstrap_z sample-level; glyph-grouped deferred if promote",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    np.savez_compressed(OUT / "paired_scores.npz", o_pin0=o_z, o_cand=o_p, yt=yt_all)
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2, default=float))
    return 0 if not promote else 0


if __name__ == "__main__":
    raise SystemExit(main())
