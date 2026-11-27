#!/usr/bin/env python3
"""Exp24: frozen mouse-vision alexnet_bn_ir features.7 vs contour-PCA vs RC5∘Sinkhorn.

Arms (Codex GO_WITH_FIXES):
  A — contour-PCA image targets + matched ridge decoder
  B — frozen features.7 → bank PCA→384 + same ridge decoder
  C — protected fuse_rc5_a0.5 ∘ Sinkhorn (PIN0 recipe; support from Zi)

Primary representation test: B−A raw Recall@20 (before Sinkhorn).
Competitive test: B−C official OCF with promote gates.
Fold-0 both mice first; Fold-1 only if feasibility screen passes.
ALLOW_KAGGLE_SUBMIT=False. Local MPS/CPU. No submit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA

from run_exp17_t2_sk_rank_support import (
    ALPHA,
    BETA,
    FOLDS,
    N_S1,
    N_S2,
    N_S3,
    N_SK,
    PIN0_SHA,
    SEED,
    TAU_SK,
    W_3VIEW,
    TOP_M,
    K_ACT,
    build_view_pack,
    load_S,
    load_rc5,
    logits_for,
    mbr_from_support,
    prepare_Zi,
    sinkhorn_knopp,
)
from siclink.autoresearch.closed_set_cv import CACHE, explode, load_raw, pool
from siclink.features import load_pictures
from siclink.mouse_vision_features import (
    LAYER_NAME,
    cache_key,
    extract_features7,
    load_alexnet_bn_ir,
    pictures_content_sha,
    sha256_file,
)
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.validation import build_fold_protocol
from siclink.whitened_features import contour_pca_targets, embed_whitened

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp24_mouse_vision_t2"
MV_CKPT = ROOT / "third_party" / "mouse-vision" / "model_ckpts" / "alexnet_bn_ir.pt"
MV_COMMIT = "5c1e85dfd2cc805873f0e6c71d11d070f3fadf6f"
TARGET_D = 384
RIDGE_ALPHAS = np.logspace(-2, 4, 13)
POLARITY = "white_on_black"  # preregistered competition convention


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def peak_rss_mb() -> float:
    # macOS ru_maxrss is bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def l2_normalize(X: np.ndarray) -> np.ndarray:
    return (X / np.linalg.norm(X, axis=1, keepdims=True).clip(1e-8)).astype(np.float32)


def fit_bank_pca(flat: np.ndarray, d: int = TARGET_D) -> tuple[np.ndarray, dict]:
    """Unsupervised PCA on candidate bank features → L2-normalized d-dim."""
    mu = flat.mean(0, keepdims=True).astype(np.float32)
    xc = flat - mu
    k = min(d, xc.shape[0] - 1, xc.shape[1])
    pca = PCA(n_components=k, svd_solver="randomized", random_state=SEED)
    z = pca.fit_transform(xc).astype(np.float32)
    z = l2_normalize(z)
    return z, {"mu": mu, "pca": pca, "k": k}


def apply_bank_pca(flat: np.ndarray, state: dict) -> np.ndarray:
    z = state["pca"].transform(flat - state["mu"]).astype(np.float32)
    return l2_normalize(z)


def fit_ridge_decoder(X: np.ndarray, y_idx: np.ndarray, code: np.ndarray) -> dict:
    """Train-only RidgeCV: neural X → image code rows. Returns weights + alpha."""
    Y = code[y_idx]
    # Center X using train only; keep Y already L2-normalized
    x_mu = X.mean(0, keepdims=True).astype(np.float32)
    Xc = X - x_mu
    model = RidgeCV(alphas=RIDGE_ALPHAS, fit_intercept=False)
    model.fit(Xc, Y)
    W = np.asarray(model.coef_, np.float32)  # [d_out, d_in]
    return {
        "W": W,
        "x_mu": x_mu,
        "alpha": float(model.alpha_),
        "d_in": int(X.shape[1]),
        "d_out": int(Y.shape[1]),
    }


def predict_emb(dec: dict, X: np.ndarray) -> np.ndarray:
    z = (X - dec["x_mu"]) @ dec["W"].T
    return l2_normalize(z)


def cosine_logits(Z: np.ndarray, code: np.ndarray) -> np.ndarray:
    return (Z @ code.T).astype(np.float32)


def ranks_of_true(logits: np.ndarray, yi: np.ndarray) -> np.ndarray:
    """1-based rank of true class column (higher logit = better)."""
    N = len(yi)
    # rank = 1 + count of columns strictly better
    true_scores = logits[np.arange(N), yi]
    # ties: count others >= true as better (conservative)
    better = (logits > true_scores[:, None]).sum(1)
    ties = (logits == true_scores[:, None]).sum(1) - 1
    return (1 + better + ties).astype(np.int32)


def recall_at_k(ranks: np.ndarray, k: int = 20) -> float:
    return float((ranks <= k).mean())


def top1(ranks: np.ndarray) -> float:
    return float((ranks == 1).mean())


def sinkhorn_mbr_zi(Zi, classes, S):
    """Protected RC5∘Sinkhorn / PIN0: support from Zi."""
    P = sinkhorn_knopp(Zi)
    pred, top, cand, post = mbr_from_support(P, classes, S, Zi)
    return pred, P


def decode_ab_ocf(logits, classes, S):
    """Identical downstream for A/B after matched decoder: CSLS + Zi-support Sinkhorn-MBR."""
    Zi = prepare_Zi(logits)
    pred, P = sinkhorn_mbr_zi(Zi, classes, S)
    return pred, Zi, P


def load_or_build_mv_targets(bin_pics: np.ndarray, device) -> tuple[np.ndarray, dict]:
    assert MV_CKPT.is_file(), f"missing checkpoint {MV_CKPT}"
    ckpt_sha = sha256_file(MV_CKPT)
    pics_sha = pictures_content_sha(bin_pics)
    key = cache_key(ckpt_sha, POLARITY, pics_sha)
    cache_dir = OUT / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"mv_f7_pca{TARGET_D}_{key}.npz"
    meta = {
        "ckpt_sha256": ckpt_sha,
        "pics_sha256": pics_sha,
        "cache_key": key,
        "layer": LAYER_NAME,
        "polarity": POLARITY,
        "target_d": TARGET_D,
        "mv_commit": MV_COMMIT,
        "preprocess": "u8/255 RGB-replicate ImageNet-norm native-64x64 no-aug",
    }
    if cache_path.exists():
        z = np.load(cache_path)
        targets = z["targets"].astype(np.float32)
        flat = z["flat"].astype(np.float32)
        log(f"MV cache hit {cache_path.name} shape={targets.shape}")
        meta["flat_dim"] = int(flat.shape[1])
        meta["feat_std"] = float(flat.std())
        return targets, meta

    log(f"Extracting {LAYER_NAME} for {len(bin_pics)} glyphs on {device}…")
    t0 = time.perf_counter()
    model = load_alexnet_bn_ir(MV_CKPT, device=device)
    flat = extract_features7(model, bin_pics, device=device, polarity=POLARITY)
    log(f"  flat={flat.shape} std={flat.std():.4f} finite={np.isfinite(flat).all()} ({time.perf_counter()-t0:.1f}s)")
    targets, pca_state = fit_bank_pca(flat, TARGET_D)
    # persist arrays only (sklearn pca refit from flat if needed)
    np.savez_compressed(
        cache_path,
        targets=targets,
        flat=flat,
        mu=pca_state["mu"],
        components=pca_state["pca"].components_.astype(np.float32),
        explained=pca_state["pca"].explained_variance_ratio_.astype(np.float32),
    )
    meta["flat_dim"] = int(flat.shape[1])
    meta["feat_std"] = float(flat.std())
    meta["cache_path"] = str(cache_path)
    (cache_dir / f"mv_meta_{key}.json").write_text(json.dumps(meta, indent=2))
    return targets, meta


def run_slot(fold, mouse, root, bin_pics, S, memo, targets_A, targets_B, device):
    key = f"f{fold}_{mouse}"
    proto = build_fold_protocol(root, fold=fold)
    assert (
        sum(1 for it in proto["val_s1"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s2"] if it["mouse"] == mouse),
        sum(1 for it in proto["val_s3"] if it["mouse"] == mouse),
    ) == (N_S1, N_S2, N_S3)
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
    yt = np.array([int(it["target"]) for it in items], np.int64)
    assert len(items) == N_S2

    base_raw = {k: load_raw(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    rc5_raw = {k: load_rc5(k, b) for k, b in proto["blocks"].items() if k.startswith(mouse + "/")}
    # spike side fixed: same packs for A/B/C
    pb = build_view_pack(base_raw, fit, targets_A, torch.device("cpu"))
    pr = build_view_pack(rc5_raw, fit, targets_A, torch.device("cpu"))
    classes = pb["classes"]
    c2i = {int(c): i for i, c in enumerate(classes)}
    yi = np.array([c2i[int(t)] for t in yt], np.int64)

    # Arm C: protected fuse_rc5_a0.5 ∘ Sinkhorn (Zi support)
    Zi_b = prepare_Zi(logits_for(pb, items, torch.device("cpu")))
    Zi_r = prepare_Zi(logits_for(pr, items, torch.device("cpu")))
    Zi_c = (1.0 - ALPHA) * Zi_b + ALPHA * Zi_r
    pred_c, P_c = sinkhorn_mbr_zi(Zi_c, classes, S)
    o_c = eval_ocf_closed_bank(pred_c, yt, bin_pics, memo, n_workers=1).astype(np.float64)

    # Matched neural features for A/B: RC5 whitened 256-d (held spike rep fixed)
    Xrg_fit, y_fit, _ = explode(pr["rg"], fit)
    Zw_fit = embed_whitened(pr["st"], Xrg_fit).astype(np.float32)
    y_fit_i = np.array([c2i[int(v)] for v in y_fit], np.int64)
    Xr_val = np.stack([pool(pr["rg"], it, huber=True) for it in items]).astype(np.float32)
    Zw_val = embed_whitened(pr["st"], Xr_val).astype(np.float32)

    code_A = l2_normalize(np.asarray(targets_A[classes], np.float32))
    code_B = l2_normalize(np.asarray(targets_B[classes], np.float32))

    dec_A = fit_ridge_decoder(Zw_fit, y_fit_i, code_A)
    dec_B = fit_ridge_decoder(Zw_fit, y_fit_i, code_B)
    log(f"  {key} ridge α_A={dec_A['alpha']:.4g} α_B={dec_B['alpha']:.4g}")

    Za = predict_emb(dec_A, Zw_val)
    Zb = predict_emb(dec_B, Zw_val)
    La = cosine_logits(Za, code_A)
    Lb = cosine_logits(Zb, code_B)

    # Raw retrieval BEFORE Sinkhorn
    ranks_A = ranks_of_true(La, yi)
    ranks_B = ranks_of_true(Lb, yi)
    # Also RC5 raw Zi ranks for context
    ranks_C_raw = ranks_of_true(Zi_c, yi)

    pred_A, Zi_A, P_A = decode_ab_ocf(La, classes, S)
    pred_B, Zi_B, P_B = decode_ab_ocf(Lb, classes, S)
    o_A = eval_ocf_closed_bank(pred_A, yt, bin_pics, memo, n_workers=1).astype(np.float64)
    o_B = eval_ocf_closed_bank(pred_B, yt, bin_pics, memo, n_workers=1).astype(np.float64)

    # Post-Sinkhorn ranks from Zi (assignment stage)
    ranks_A_sk = ranks_of_true(Zi_A, yi)
    ranks_B_sk = ranks_of_true(Zi_B, yi)

    z_BA = paired_sample_bootstrap_z(o_B, o_A, n_boot=500, seed=SEED + fold * 17)
    z_BC = paired_sample_bootstrap_z(o_B, o_c, n_boot=500, seed=SEED + fold * 19 + 1)

    slot = OUT / "slots" / key
    slot.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        slot / "paired_scores.npz",
        o_A=o_A,
        o_B=o_B,
        o_C=o_c,
        yt=yt,
        ranks_A=ranks_A,
        ranks_B=ranks_B,
        ranks_C_raw=ranks_C_raw,
        ranks_A_sk=ranks_A_sk,
        ranks_B_sk=ranks_B_sk,
        pred_A=pred_A,
        pred_B=pred_B,
        pred_C=pred_c,
    )
    np.savez_compressed(
        slot / "decoders.npz",
        W_A=dec_A["W"],
        W_B=dec_B["W"],
        x_mu_A=dec_A["x_mu"],
        x_mu_B=dec_B["x_mu"],
        alpha_A=np.array([dec_A["alpha"]]),
        alpha_B=np.array([dec_B["alpha"]]),
    )
    row = {
        "fold": fold,
        "mouse": mouse,
        "n": N_S2,
        "ocf_A": float(o_A.mean()),
        "ocf_B": float(o_B.mean()),
        "ocf_C": float(o_c.mean()),
        "delta_B_minus_A": float(o_B.mean() - o_A.mean()),
        "delta_B_minus_C": float(o_B.mean() - o_c.mean()),
        "z_BA": float(z_BA["z"]),
        "z_BC": float(z_BC["z"]),
        "ci95_BA": z_BA["ci95"],
        "ci95_BC": z_BC["ci95"],
        "r20_A": recall_at_k(ranks_A, 20),
        "r20_B": recall_at_k(ranks_B, 20),
        "r20_C_raw": recall_at_k(ranks_C_raw, 20),
        "r20_A_sk": recall_at_k(ranks_A_sk, 20),
        "r20_B_sk": recall_at_k(ranks_B_sk, 20),
        "top1_A": top1(ranks_A),
        "top1_B": top1(ranks_B),
        "top1_C_raw": top1(ranks_C_raw),
        "median_rank_A": float(np.median(ranks_A)),
        "median_rank_B": float(np.median(ranks_B)),
        "median_rank_C_raw": float(np.median(ranks_C_raw)),
        "delta_r20_BA": recall_at_k(ranks_B, 20) - recall_at_k(ranks_A, 20),
        "ridge_alpha_A": dec_A["alpha"],
        "ridge_alpha_B": dec_B["alpha"],
        "peak_rss_mb": peak_rss_mb(),
    }
    return row


def feasibility_pass(rows_f0: list[dict]) -> tuple[bool, str]:
    """Codex screen: B↑ pooled R@20 vs A; mice2 R@20 ≥ flat; B↑ pooled OCF vs C; no mouse OCF down."""
    if len(rows_f0) < 2:
        return False, "incomplete_fold0"
    r20_gain = float(np.mean([r["delta_r20_BA"] for r in rows_f0]))
    mice2 = [r for r in rows_f0 if r["mouse"] == "mice2"]
    if not mice2:
        return False, "missing_mice2"
    mice2_r20 = float(mice2[0]["delta_r20_BA"])
    ocf_gain = float(np.mean([r["delta_B_minus_C"] for r in rows_f0]))
    mouse_ocf = {
        m: float(np.mean([r["delta_B_minus_C"] for r in rows_f0 if r["mouse"] == m]))
        for m in ("mice1", "mice2")
    }
    ok = (
        r20_gain > 0
        and mice2_r20 >= 0
        and ocf_gain > 0
        and all(v >= 0 for v in mouse_ocf.values())
    )
    reason = (
        f"r20_gain={r20_gain:+.4f} mice2_r20={mice2_r20:+.4f} "
        f"ocf_vs_C={ocf_gain:+.4f} mouse_ocf={mouse_ocf}"
    )
    return ok, reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0", help="comma folds, e.g. 0 or 0,1")
    ap.add_argument("--mice", default="mice1,mice2")
    ap.add_argument("--force-fold1", action="store_true", help="run fold1 even if screen fails")
    args = ap.parse_args()
    folds = tuple(int(x) for x in args.folds.split(",") if x.strip() != "")
    mice = tuple(m.strip() for m in args.mice.split(",") if m.strip())

    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "run.log").exists():
        (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"Exp24 mouse-vision T2 features.7 device={device} folds={folds} mice={mice}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    pics = load_pictures(root)
    bin_pics = binarize_glyphs(pics)
    memo_path = ROOT / ".cache_tmp" / "exact_pair_ocf_memo.npz"
    if not memo_path.exists():
        memo_path = CACHE / "exact_pair_ocf_memo.npz"
    memo = ExactPairOCFMemo(memo_path)
    S = load_S(memo)

    targets_A, _ = contour_pca_targets(bin_pics, d=TARGET_D, device=torch.device("cpu"))
    targets_A = np.asarray(targets_A, np.float32)
    targets_B, mv_meta = load_or_build_mv_targets(bin_pics, device)

    protocol = {
        "exp": "exp24_mouse_vision_t2",
        "arms": {
            "A": "contour_pca_384 + ridgeCV decoder + CSLS/Sinkhorn-MBR(Zi)",
            "B": "alexnet_bn_ir features.7 → PCA384 + same ridgeCV + same decode",
            "C": "fuse_rc5_a0.5 ∘ Sinkhorn (PIN0 Zi-support MBR)",
        },
        "layer": LAYER_NAME,
        "polarity": POLARITY,
        "mv_commit": MV_COMMIT,
        "mv_ckpt_sha256": mv_meta["ckpt_sha256"],
        "mv_meta": mv_meta,
        "pin0_sha": PIN0_SHA,
        "target_d": TARGET_D,
        "ridge_alphas": RIDGE_ALPHAS.tolist(),
        "allow_kaggle_submit": False,
        "codex_preimpl": "GO_WITH_FIXES",
        "codex_review_dir": "runs/exp24_mouse_vision_t2/codex/review_01_preimpl",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2, default=float))

    rows = []
    stop_after_f0 = False
    for fold in folds:
        if fold == 1 and not args.force_fold1:
            f0 = [r for r in rows if r["fold"] == 0]
            ok, reason = feasibility_pass(f0)
            log(f"Fold-0 feasibility screen: pass={ok} ({reason})")
            if not ok:
                stop_after_f0 = True
                log("SKIP Fold-1 per Codex screen (use --force-fold1 to override)")
                break
        for mouse in mice:
            log(f"=== f{fold}_{mouse} ===")
            row = run_slot(fold, mouse, root, bin_pics, S, memo, targets_A, targets_B, device)
            log(
                f"  OCF A={row['ocf_A']:.3f} B={row['ocf_B']:.3f} C={row['ocf_C']:.3f} "
                f"ΔBA={row['delta_B_minus_A']:+.3f} ΔBC={row['delta_B_minus_C']:+.3f} "
                f"R@20 A={row['r20_A']:.3f} B={row['r20_B']:.3f} Craw={row['r20_C_raw']:.3f}"
            )
            rows.append(row)
            memo.save()
            (OUT / "partial_rows.json").write_text(json.dumps(rows, indent=2, default=float))

    # Aggregate
    def pooled(metric):
        return float(np.mean([r[metric] for r in rows])) if rows else float("nan")

    table = {}
    for fold in sorted({r["fold"] for r in rows}):
        for mouse in ("mice1", "mice2"):
            hit = [r for r in rows if r["fold"] == fold and r["mouse"] == mouse]
            if hit:
                table[f"f{fold}_{mouse}"] = {
                    "A": hit[0]["ocf_A"],
                    "B": hit[0]["ocf_B"],
                    "C": hit[0]["ocf_C"],
                    "r20_A": hit[0]["r20_A"],
                    "r20_B": hit[0]["r20_B"],
                    "delta_BA": hit[0]["delta_B_minus_A"],
                    "delta_BC": hit[0]["delta_B_minus_C"],
                }

    o_B = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_B"] for r in rows]) if rows else np.array([])
    o_A = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_A"] for r in rows]) if rows else np.array([])
    o_C = np.concatenate([np.load(OUT / "slots" / f"f{r['fold']}_{r['mouse']}" / "paired_scores.npz")["o_C"] for r in rows]) if rows else np.array([])
    z_BA = paired_sample_bootstrap_z(o_B, o_A, n_boot=500, seed=24) if len(rows) else {"z": 0.0, "ci95": [0, 0]}
    z_BC = paired_sample_bootstrap_z(o_B, o_C, n_boot=500, seed=25) if len(rows) else {"z": 0.0, "ci95": [0, 0]}

    delta_BC = pooled("delta_B_minus_C")
    delta_BA = pooled("delta_B_minus_A")
    delta_r20 = pooled("delta_r20_BA")
    per_fold_bc = {
        f: float(np.mean([r["delta_B_minus_C"] for r in rows if r["fold"] == f]))
        for f in sorted({r["fold"] for r in rows})
    }
    mouse_bc = {
        m: float(np.mean([r["delta_B_minus_C"] for r in rows if r["mouse"] == m]))
        for m in ("mice1", "mice2")
        if any(r["mouse"] == m for r in rows)
    }
    full = len(rows) == 4
    gates = {
        "delta_T2_ge_0.30_vs_C": delta_BC >= 0.30,
        "em_ge_0.10": (delta_BC / 3) >= 0.10,
        "z_ge_2.5": float(z_BC["z"]) >= 2.5,
        "per_fold_positive": all(v > 0 for v in per_fold_bc.values()) if per_fold_bc else False,
        "no_mouse_regression": all(v >= 0 for v in mouse_bc.values()) if mouse_bc else False,
        "full_2fold_both_mice": full,
        "r20_B_beats_A": delta_r20 > 0,
    }
    # Representation falsification: no raw R@20 gain especially mice2
    mice2_rows = [r for r in rows if r["mouse"] == "mice2"]
    rep_fail = (delta_r20 <= 0) or (
        mice2_rows and float(np.mean([r["delta_r20_BA"] for r in mice2_rows])) < 0
    )
    if full and all(gates.values()):
        verdict = "KEEP"
    elif rep_fail and delta_BC <= 0:
        verdict = "KILL"
    else:
        verdict = "KILL" if (delta_BC < 0.30 or not full) else "REVISE_WITH_SPECIFIC_DEFECT"

    summary = {
        "exp": "exp24_mouse_vision_t2",
        "rows": rows,
        "table_ocf": table,
        "pooled_ocf_A": pooled("ocf_A"),
        "pooled_ocf_B": pooled("ocf_B"),
        "pooled_ocf_C": pooled("ocf_C"),
        "delta_B_minus_A_ocf": delta_BA,
        "delta_B_minus_C_ocf": delta_BC,
        "delta_r20_BA": delta_r20,
        "pooled_r20_A": pooled("r20_A"),
        "pooled_r20_B": pooled("r20_B"),
        "pooled_r20_C_raw": pooled("r20_C_raw"),
        "z_BA": float(z_BA["z"]),
        "z_BC": float(z_BC["z"]),
        "ci95_BA": z_BA["ci95"],
        "ci95_BC": z_BC["ci95"],
        "per_fold_delta_BC": per_fold_bc,
        "mouse_delta_BC": mouse_bc,
        "gates": gates,
        "rep_hypothesis_falsified": bool(rep_fail),
        "feasibility_stopped_fold1": stop_after_f0,
        "verdict_pre_codex": verdict,
        "elapsed_s": time.perf_counter() - t0,
        "peak_rss_mb": peak_rss_mb(),
        "device": str(device),
        "mv_meta": mv_meta,
        "allow_kaggle_submit": False,
        "pin0_sha": PIN0_SHA,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in summary if k != "rows"}, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
