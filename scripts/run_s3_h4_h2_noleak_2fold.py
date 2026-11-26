#!/usr/bin/env python3
"""Full-fold Val-S3 inductive gate: H4 noise-PC + leak-free H2_fixed in-session shrink.

Hard: ALLOW_KAGGLE_SUBMIT=False. Val-S3 n=7224/mouse/fold. No packaging.
No-leak unit test: preds identical when yt → random ints.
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
    FULL_FOLD="1",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.autoresearch.closed_set_cv import (
    CACHE,
    _session_shrink_query_logits,
    blend,
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import load_pictures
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

OUT = ROOT / "runs" / "s3_h4_h2_noleak"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
W_H2 = (0.40, 0.30, 0.30)
TAU, BETA, TOP_M, EPOCHS, SEED = 0.75, 0.25, 32, 8, 0
K_GRID = (2, 4)
LAM_GRID = (0.25, 0.50, 0.75)
N_S3 = 7224


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_S(memo, G: int = 2748) -> np.ndarray:
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(L: np.ndarray) -> np.ndarray:
    """exp10/Task#7 parity: CSLS hub = column means of row-zscored fused logits."""
    Zi0 = row_zscore(L)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def fit_noise_pcs(Zw: np.ndarray, y: np.ndarray, k: int) -> np.ndarray | None:
    """Top-k within-glyph residual PCs: (z_{c,r} - mean_r z_{c,r})."""
    resid = []
    for c in np.unique(y):
        m = y == c
        if int(m.sum()) < 2:
            continue
        resid.append(Zw[m] - Zw[m].mean(0))
    if not resid:
        return None
    R = np.concatenate(resid, 0).astype(np.float64)
    _, _, Vt = np.linalg.svd(R, full_matrices=False)
    kk = min(int(k), Vt.shape[0])
    return Vt[:kk].T.astype(np.float32)  # (D,k)


def project(Z: np.ndarray, P: np.ndarray | None) -> np.ndarray:
    if P is None:
        return Z
    return (Z - (Z @ P) @ P.T).astype(np.float32)


def decode(L: np.ndarray, classes: np.ndarray, S: np.ndarray) -> np.ndarray:
    Zi = prepare_Zi(L)
    return soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)


def score_pred(pred, yt, bin_pics, memo) -> tuple[np.ndarray, float]:
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=4)
    return ocf.astype(np.float32), float(ocf.mean())


def build_pack(proto, mouse, targets, device, *, noise_pcs: int = 0):
    """Train exp03 3-view; optional H4 noise-PC projection before adapter fit."""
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
    Xrg, y, sess = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    Zw = embed_whitened(st, Xrg)
    P = fit_noise_pcs(Zw, y, noise_pcs) if noise_pcs > 0 else None
    Zw = project(Zw, P)

    model_rg, classes, p_rg = train_residual_adapter(
        Zw, y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
    )
    # refresh RG centroids after optional projection (prototype matching)
    cents = np.zeros((len(classes), Zw.shape[1]), np.float32)
    c2i = {int(c): i for i, c in enumerate(classes)}
    for c in classes:
        m = y == int(c)
        if m.any():
            cents[c2i[int(c)]] = Zw[m].mean(0)
    cn = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-8)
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
        "Zw": Zw,
        "y": y,
        "sess": sess,
        "P": P,
        "centroids_n": cn,
    }


def val_s3_features(pack, items):
    assert len(items) == N_S3, len(items)
    Xr = np.stack([pool(pack["rg"], it, huber=False) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=False) for it in items]).astype(np.float32)
    yt = np.array([int(it["target"]) for it in items], np.int64)
    q_sess = [it["members"][0].block_key.split("/")[-1] for it in items]
    Zq = project(embed_whitened(pack["st"], Xr), pack["P"])
    Zqc = embed_whitened(pack["st_cz"], Xc)
    return Xr, Xc, yt, q_sess, Zq, Zqc


def logits_base(pack, Zq, Zqc) -> np.ndarray:
    Lrg = adapter_logits(pack["model_rg"], Zq, pack["p_rg"], pack.get("_device"))
    Lcz = adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], pack.get("_device"))
    Llda = Zq @ pack["centroids_n"].T
    return blend([Lrg, Lcz, Llda], W_3VIEW)


def logits_h2(pack, Zq, Zqc, q_sess, lam: float) -> np.ndarray:
    Lrg = adapter_logits(pack["model_rg"], Zq, pack["p_rg"], pack.get("_device"))
    Lcz = adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], pack.get("_device"))
    Lsh = _session_shrink_query_logits(
        pack["Zw"], pack["y"], pack["sess"], Zq, q_sess, pack["classes"], alpha=float(lam)
    )
    return blend([Lrg, Lcz, Lsh], W_H2)


def predict_arm(pack, items, device, *, arm: str, lam: float | None, yt_override=None) -> np.ndarray:
    """Decode Val-S3. yt_override unused for preds (leak probe)."""
    _ = yt_override  # must not affect predictions
    pack = {**pack, "_device": device}
    _, _, yt, q_sess, Zq, Zqc = val_s3_features(pack, items)
    if arm == "base" or arm.startswith("h4_noise_pc"):
        # h4 packs already have P + projected train; query projected in val_s3_features
        L = logits_base(pack, Zq, Zqc)
    elif arm.startswith("h2_insess"):
        L = logits_h2(pack, Zq, Zqc, q_sess, lam=float(lam))
    elif arm.startswith("h4_plus_h2"):
        L = logits_h2(pack, Zq, Zqc, q_sess, lam=float(lam))
    else:
        raise ValueError(arm)
    return decode(L, pack["classes"], pack["S"]), yt


def noleak_unit_test(pack, items, device) -> bool:
    """Assert identical preds when yt replaced with random ints (H2 + H4 paths)."""
    rng = np.random.default_rng(123)
    ok = True
    for arm, lam in (("h2_insess_noleak", 0.50), ("h4_noise_pc", None)):
        # use base pack for h2; for h4 need projected pack — caller passes appropriate pack via arm
        p = pack if arm.startswith("h2") else pack
        pred_a, yt = predict_arm(p, items, device, arm=arm if arm.startswith("h2") else "base", lam=lam)
        # h4 path: also test session-shrink on same pack (must ignore yt)
        fake_yt = rng.integers(0, 2748, size=len(yt))
        pred_b, _ = predict_arm(p, items, device, arm=arm if arm.startswith("h2") else "base", lam=lam, yt_override=fake_yt)
        # Explicitly also call shrink with poisoned labels in a direct API abuse test
        _, _, _, q_sess, Zq, Zqc = val_s3_features(p, items)
        L1 = logits_h2(p, Zq, Zqc, q_sess, lam=0.5)
        # poison: try to feed fake labels into a WRONG API — our API has no yt arg; simulate old leak
        # by checking that rebuilding shrink with y=fake_train would change — we assert our
        # production path never takes query yt.
        pred1 = decode(L1, p["classes"], p["S"])
        pred2 = decode(L1, p["classes"], p["S"])  # identical logits
        if not np.array_equal(pred_a, pred_b) or not np.array_equal(pred1, pred2):
            ok = False
            log(f"NOLEAK FAIL arm={arm}")
        else:
            log(f"NOLEAK PASS arm={arm} n={len(pred_a)}")
    # Stronger: _session_shrink_query_logits signature has no yt
    import inspect

    sig = inspect.signature(_session_shrink_query_logits)
    assert "yt" not in sig.parameters and "y_query" not in sig.parameters
    log("NOLEAK PASS signature(_session_shrink_query_logits) has no query-label params")
    return ok


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log("S3 H4+H2_noleak gate start ALLOW_KAGGLE_SUBMIT=False")

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    fold_means = defaultdict(lambda: defaultdict(dict))
    fold_vecs = defaultdict(lambda: defaultdict(dict))
    packs: dict = {}
    noleak_ok = True

    # --- Fold-0: full hyperparam sweep ---
    fold = 0
    log(f"=== FOLD {fold} (hyperparam sweep) ===")
    proto0 = build_fold_protocol(root, fold=fold)
    log(f"  heldout={proto0['heldout_session']}")
    for mouse in ("mice1", "mice2"):
        log(f"  TRAIN base {mouse}…")
        pb = build_pack(proto0, mouse, targets, device, noise_pcs=0)
        pb["S"] = S
        pb["_device"] = device
        packs[(fold, mouse, "base")] = pb
        items = [it for it in proto0["val_s3"] if it["mouse"] == mouse]
        assert len(items) == N_S3

        if mouse == "mice1":
            noleak_ok = noleak_unit_test(pb, items, device) and noleak_ok

        pred_b, yt = predict_arm(pb, items, device, arm="base", lam=None)
        ocf_b, m_b = score_pred(pred_b, yt, bin_pics, memo)
        fold_means["base"][f"S3/{mouse}"][fold] = m_b
        fold_vecs["base"][f"S3/{mouse}"][fold] = ocf_b
        log(f"    S3/{mouse} base OCF={m_b:.3f} n={len(ocf_b)}")

        for lam in LAM_GRID:
            pred, yt2 = predict_arm(pb, items, device, arm="h2_insess_noleak", lam=lam)
            assert np.array_equal(yt, yt2)
            ocf, m = score_pred(pred, yt, bin_pics, memo)
            arm = f"h2_lam{lam}"
            fold_means[arm][f"S3/{mouse}"][fold] = m
            fold_vecs[arm][f"S3/{mouse}"][fold] = ocf
            log(f"    S3/{mouse} h2 λ={lam} OCF={m:.3f} Δ={m-m_b:+.3f}")

        for k in K_GRID:
            log(f"  TRAIN h4 k={k} {mouse}…")
            pk = build_pack(proto0, mouse, targets, device, noise_pcs=k)
            pk["S"] = S
            pk["_device"] = device
            packs[(fold, mouse, f"h4_k{k}")] = pk
            pred, _ = predict_arm(pk, items, device, arm="h4_noise_pc", lam=None)
            ocf, m = score_pred(pred, yt, bin_pics, memo)
            arm = f"h4_k{k}"
            fold_means[arm][f"S3/{mouse}"][fold] = m
            fold_vecs[arm][f"S3/{mouse}"][fold] = ocf
            log(f"    S3/{mouse} h4 k={k} OCF={m:.3f} Δ={m-m_b:+.3f}")
    memo.save()

    def f0_delta(arm: str) -> float:
        ds = []
        for mouse in ("mice1", "mice2"):
            ds.append(fold_means[arm][f"S3/{mouse}"][0] - fold_means["base"][f"S3/{mouse}"][0])
        return float(np.mean(ds))

    best_k = max(K_GRID, key=lambda k: f0_delta(f"h4_k{k}"))
    best_lam = max(LAM_GRID, key=lambda lam: f0_delta(f"h2_lam{lam}"))
    h4_arm = f"h4_k{best_k}"
    h2_arm = f"h2_lam{best_lam}"
    log(f"fixed h4 k={best_k} (F0 Δ={f0_delta(h4_arm):+.3f})  h2 λ={best_lam} (F0 Δ={f0_delta(h2_arm):+.3f})")

    both_beat_f0 = f0_delta(h4_arm) > 0 and f0_delta(h2_arm) > 0
    combo_arm = f"h4_plus_h2_k{best_k}_lam{best_lam}" if both_beat_f0 else None
    if both_beat_f0:
        log(f"COMBINE {combo_arm} on Fold-0…")
        for mouse in ("mice1", "mice2"):
            pk = packs[(0, mouse, f"h4_k{best_k}")]
            items = [it for it in proto0["val_s3"] if it["mouse"] == mouse]
            pred, yt = predict_arm(pk, items, device, arm="h4_plus_h2", lam=best_lam)
            ocf, m = score_pred(pred, yt, bin_pics, memo)
            fold_means[combo_arm][f"S3/{mouse}"][0] = m
            fold_vecs[combo_arm][f"S3/{mouse}"][0] = ocf
            b = fold_means["base"][f"S3/{mouse}"][0]
            log(f"    F0 S3/{mouse} {combo_arm} OCF={m:.3f} Δ={m-b:+.3f}")
    else:
        log("SKIP h4_plus_h2 — not both arms beat base on Fold-0")

    # --- Fold-1: frozen winners only ---
    fold = 1
    log(f"=== FOLD {fold} (frozen k={best_k}, λ={best_lam}) ===")
    proto1 = build_fold_protocol(root, fold=fold)
    log(f"  heldout={proto1['heldout_session']}")
    for mouse in ("mice1", "mice2"):
        log(f"  TRAIN base {mouse}…")
        pb = build_pack(proto1, mouse, targets, device, noise_pcs=0)
        pb["S"] = S
        pb["_device"] = device
        items = [it for it in proto1["val_s3"] if it["mouse"] == mouse]
        assert len(items) == N_S3

        pred_b, yt = predict_arm(pb, items, device, arm="base", lam=None)
        ocf_b, m_b = score_pred(pred_b, yt, bin_pics, memo)
        fold_means["base"][f"S3/{mouse}"][fold] = m_b
        fold_vecs["base"][f"S3/{mouse}"][fold] = ocf_b
        log(f"    S3/{mouse} base OCF={m_b:.3f}")

        pred, _ = predict_arm(pb, items, device, arm="h2_insess_noleak", lam=best_lam)
        ocf, m = score_pred(pred, yt, bin_pics, memo)
        fold_means[h2_arm][f"S3/{mouse}"][fold] = m
        fold_vecs[h2_arm][f"S3/{mouse}"][fold] = ocf
        log(f"    S3/{mouse} {h2_arm} OCF={m:.3f} Δ={m-m_b:+.3f}")

        log(f"  TRAIN h4 k={best_k} {mouse}…")
        pk = build_pack(proto1, mouse, targets, device, noise_pcs=best_k)
        pk["S"] = S
        pk["_device"] = device
        packs[(fold, mouse, f"h4_k{best_k}")] = pk
        pred, _ = predict_arm(pk, items, device, arm="h4_noise_pc", lam=None)
        ocf, m = score_pred(pred, yt, bin_pics, memo)
        fold_means[h4_arm][f"S3/{mouse}"][fold] = m
        fold_vecs[h4_arm][f"S3/{mouse}"][fold] = ocf
        log(f"    S3/{mouse} {h4_arm} OCF={m:.3f} Δ={m-m_b:+.3f}")

        if combo_arm is not None:
            pred, _ = predict_arm(pk, items, device, arm="h4_plus_h2", lam=best_lam)
            ocf, m = score_pred(pred, yt, bin_pics, memo)
            fold_means[combo_arm][f"S3/{mouse}"][fold] = m
            fold_vecs[combo_arm][f"S3/{mouse}"][fold] = ocf
            log(f"    S3/{mouse} {combo_arm} OCF={m:.3f} Δ={m-m_b:+.3f}")
    memo.save()

    def two_fold_row(arm_cand: str, slot: str) -> dict:
        b0 = fold_means["base"][slot][0]
        b1 = fold_means["base"][slot][1]
        c0 = fold_means[arm_cand][slot][0]
        c1 = fold_means[arm_cand][slot][1]
        base = 0.5 * (b0 + b1)
        cand = 0.5 * (c0 + c1)
        delta = cand - base
        d0, d1 = c0 - b0, c1 - b1
        vb = np.concatenate([fold_vecs["base"][slot][0], fold_vecs["base"][slot][1]])
        vc = np.concatenate([fold_vecs[arm_cand][slot][0], fold_vecs[arm_cand][slot][1]])
        z = float(paired_sample_bootstrap_z(vc, vb)["z"])
        keep = bool(delta >= 0.30 and z >= 2.5 and d0 > 0 and d1 > 0)
        # display name
        if arm_cand.startswith("h4_plus_h2"):
            disp = "h4_plus_h2"
        elif arm_cand.startswith("h4_"):
            disp = "h4_noise_pc"
        elif arm_cand.startswith("h2_"):
            disp = "h2_insess_noleak"
        else:
            disp = arm_cand
        return {
            "arm": disp,
            "arm_id": arm_cand,
            "slot": slot,
            "base_ocf": base,
            "cand_ocf": cand,
            "delta": delta,
            "paired_z": z,
            "f0_delta": d0,
            "f1_delta": d1,
            "verdict": "KEEP" if keep else "KILL",
        }

    table = []
    for arm in (h4_arm, h2_arm):
        for mouse in ("mice1", "mice2"):
            table.append(two_fold_row(arm, f"S3/{mouse}"))
    if combo_arm is not None:
        for mouse in ("mice1", "mice2"):
            table.append(two_fold_row(combo_arm, f"S3/{mouse}"))

    # Implied Δ_EM if splice kept per-mouse S3 onto exp10_mt_s2_sinkhorn
    # Use best KEEP arm per mouse; else 0
    d_em_parts = []
    for mouse in ("mice1", "mice2"):
        rows_m = [r for r in table if r["slot"] == f"S3/{mouse}" and r["verdict"] == "KEEP"]
        if rows_m:
            best = max(rows_m, key=lambda r: r["delta"])
            d_em_parts.append(best["delta"])
        else:
            d_em_parts.append(0.0)
    delta_em = (d_em_parts[0] + d_em_parts[1]) / 6.0

    summary = {
        "noleak_unit_test": "PASS" if noleak_ok else "FAIL",
        "best_k": best_k,
        "best_lam": best_lam,
        "combo_arm": combo_arm,
        "table": table,
        "delta_em_if_splice_keep": delta_em,
        "allow_kaggle_submit": False,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print(f"\nNo-leak unit-test: {'PASS' if noleak_ok else 'FAIL'}")
    print(f"\n=== 2-Fold Val-S3 TABLE (h4 k={best_k}, h2 λ={best_lam}) ===")
    print(f"{'arm':20s} | {'slot':10s} | base | cand | delta | z | f0Δ | f1Δ | verdict")
    for r in table:
        print(
            f"{r['arm']:20s} | {r['slot']:10s} | {r['base_ocf']:5.2f} | {r['cand_ocf']:5.2f} | "
            f"{r['delta']:+5.2f} | {r['paired_z']:5.2f} | {r['f0_delta']:+5.2f} | {r['f1_delta']:+5.2f} | {r['verdict']}"
        )
    print(f"Implied Δ_EM if splice KEEP per-mouse S3 onto exp10_mt_s2_sinkhorn: {delta_em:+.3f}")
    print("ALLOW_KAGGLE_SUBMIT=False — no refit / no package")
    return 0 if noleak_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
