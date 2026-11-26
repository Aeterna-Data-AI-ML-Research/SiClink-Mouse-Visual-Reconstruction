#!/usr/bin/env python3
"""TRANSDUCTIVE 1-step Sinkhorn-EM cross-day alignment on full-fold Val-S2.

Arms: procrustes_em (α, p_frac) and coral_plus_sinkhorn vs sinkhorn_only τ=0.5.
ALLOW_KAGGLE_SUBMIT=False. Tag: TRANSDUCTIVE. No packaging / no submissions/ writes.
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

TAG = "TRANSDUCTIVE"
OUT = ROOT / "runs" / "transductive_sinkhorn_em_s2"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
TAU_MBR, BETA, TOP_M = 0.75, 0.25, 32
TAU_SK, N_SK = 0.5, 20
N_REP, N_K4, N_K9 = 9, 3, 2
EPOCHS_CHAMP, EPOCHS_MT, SEED = 8, 6, 0
P_FRAC_GRID = (0.30, 0.50)
ALPHA_GRID = (0.3, 0.5, 0.7)
CORAL_LAM = 0.1
N_S2 = 2408
# Reference 2-fold sinkhorn_only means from prior gate (for Δ_EM messaging)
REF_SK = {"S2/mice1": 28.01, "S2/mice2": 25.17}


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


def cosine_logits(Zq: np.ndarray, P_tr: np.ndarray) -> np.ndarray:
    Zn = Zq / (np.linalg.norm(Zq, axis=1, keepdims=True) + 1e-8)
    Pn = P_tr / (np.linalg.norm(P_tr, axis=1, keepdims=True) + 1e-8)
    return (Zn @ Pn.T).astype(np.float32)


def score_sinkhorn(L: np.ndarray, classes, yt, S, bin_pics, memo) -> tuple[np.ndarray, float]:
    P = sinkhorn_knopp(L, tau=TAU_SK, n_iters=N_SK)
    Zi = np.log(P + 1e-12).astype(np.float32)
    pred = soft_mbr(Zi, classes, S, tau=1.0, top_m=TOP_M, K=64)
    ocf = eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=4).astype(np.float32)
    return ocf, float(ocf.mean())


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


def build_pack(proto, mouse, targets, device):
    """exp10 MT pack (prepare_Zi-parity features/prototypes)."""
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
    assert len(classes) == N_S2, (mouse, len(classes))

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
    Zw = embed_whitened(st, Xrg)
    P_tr = np.zeros((len(classes), Zw.shape[1]), np.float32)
    for g in classes:
        P_tr[g2i[int(g)]] = Zw[y == int(g)].mean(0)
    return {
        "rg": rg,
        "cz": cz,
        "st": st,
        "st_cz": st_cz,
        "model_mt": model_mt,
        "model_cz": model_cz,
        "p_mt": p_mt,
        "p_cz": p_cz,
        "classes": classes,
        "P_tr": P_tr,
        "Zw_train": Zw,
    }


def features_s2(pack, items, device):
    assert len(items) == N_S2
    Xr = np.stack([pool(pack["rg"], it, huber=True) for it in items]).astype(np.float32)
    Xc = np.stack([pool(pack["cz"], it, huber=True) for it in items]).astype(np.float32)
    Zq = embed_whitened(pack["st"], Xr)
    Zqc = embed_whitened(pack["st_cz"], Xc)
    Lmt = adapter_logits(pack["model_mt"], Zq, pack["p_mt"], device)
    Lcz = adapter_logits(pack["model_cz"], Zqc, pack["p_cz"], device)
    Llda = Zq @ pack["st"]["centroids_n"].T
    L = blend([Lmt, Lcz, Llda], W_3VIEW)
    yt = np.array([int(it["target"]) for it in items], np.int64)
    return L, Zq, yt


def orthogonal_procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """R s.t. X@R ≈ Y; R = U @ V.T from SVD(X.T @ Y)."""
    M = X.T.astype(np.float64) @ Y.astype(np.float64)
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = (U @ Vt).astype(np.float32)
    # ensure proper rotation (det≈+1)
    if np.linalg.det(R.astype(np.float64)) < 0:
        U = U.copy()
        U[:, -1] *= -1
        R = (U @ Vt).astype(np.float32)
    return R


def select_pseudo(P_sk: np.ndarray, p_frac: float) -> tuple[np.ndarray, np.ndarray]:
    conf = P_sk.max(axis=1)
    n = max(1, int(round(len(conf) * float(p_frac))))
    q_idx = np.argpartition(-conf, n - 1)[:n]
    c_idx = P_sk[q_idx].argmax(axis=1)
    return q_idx.astype(np.int64), c_idx.astype(np.int64)


def arm_procrustes(Zq, P_tr, P_sk, *, p_frac: float, alpha: float) -> np.ndarray:
    q_idx, c_idx = select_pseudo(P_sk, p_frac)
    R = orthogonal_procrustes(Zq[q_idx], P_tr[c_idx])
    Z_al = (1.0 - float(alpha)) * Zq + float(alpha) * (Zq @ R)
    return cosine_logits(Z_al, P_tr)


def matrix_sqrt_inv_sqrt(C: np.ndarray, eps: float = 1e-5):
    """Symmetric PSD → C^{1/2}, C^{-1/2} via eigh."""
    w, V = np.linalg.eigh(C.astype(np.float64))
    w = np.clip(w, eps, None)
    sqrt = (V * np.sqrt(w)) @ V.T
    inv_sqrt = (V * (1.0 / np.sqrt(w))) @ V.T
    return sqrt.astype(np.float32), inv_sqrt.astype(np.float32)


def arm_coral(Zq, Zw_train, P_tr, *, lam: float = CORAL_LAM) -> np.ndarray:
    """CORAL: Σ_tr^{1/2} Σ_s2^{-1/2} with shrinkage λ toward I."""
    D = Zq.shape[1]
    Zq0 = Zq - Zq.mean(0, keepdims=True)
    Zt0 = Zw_train - Zw_train.mean(0, keepdims=True)
    Cs = (Zq0.T @ Zq0) / max(len(Zq0) - 1, 1)
    Ct = (Zt0.T @ Zt0) / max(len(Zt0) - 1, 1)
    I = np.eye(D, dtype=np.float32)
    Cs = (1.0 - lam) * Cs + lam * I
    Ct = (1.0 - lam) * Ct + lam * I
    _, Cs_inv_sqrt = matrix_sqrt_inv_sqrt(Cs)
    Ct_sqrt, _ = matrix_sqrt_inv_sqrt(Ct)
    A = Cs_inv_sqrt @ Ct_sqrt  # map s2 → train 2nd-order
    Z_al = ((Zq - Zq.mean(0)) @ A + Zw_train.mean(0)).astype(np.float32)
    return cosine_logits(Z_al, P_tr)


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log(f"{TAG} Sinkhorn-EM Val-S2 start ALLOW_KAGGLE_SUBMIT=False")

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    fold_means = defaultdict(lambda: defaultdict(dict))
    fold_vecs = defaultdict(lambda: defaultdict(dict))

    # Fold-0: full grid; Fold-1: frozen winners
    for fold in (0, 1):
        log(f"=== FOLD {fold} ({TAG}) ===")
        proto = build_fold_protocol(root, fold=fold)
        log(f"  heldout={proto['heldout_session']}")
        for mouse in ("mice1", "mice2"):
            log(f"  TRAIN exp10 MT {mouse}…")
            pack = build_pack(proto, mouse, targets, device)
            items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
            assert len(items) == N_S2
            L, Zq, yt = features_s2(pack, items, device)
            assert L.shape == (N_S2, N_S2)
            P_sk = sinkhorn_knopp(L)
            classes = pack["classes"]
            P_tr = pack["P_tr"]

            # sinkhorn_only baseline (same L → Sinkhorn → MBR)
            ocf_sk, m_sk = score_sinkhorn(L, classes, yt, S, bin_pics, memo)
            fold_means["sinkhorn_only"][f"S2/{mouse}"][fold] = m_sk
            fold_vecs["sinkhorn_only"][f"S2/{mouse}"][fold] = ocf_sk
            log(f"    S2/{mouse} sinkhorn_only OCF={m_sk:.3f}")

            if fold == 0:
                # Arm A grid
                for p_frac in P_FRAC_GRID:
                    for alpha in ALPHA_GRID:
                        L2 = arm_procrustes(Zq, P_tr, P_sk, p_frac=p_frac, alpha=alpha)
                        ocf, m = score_sinkhorn(L2, classes, yt, S, bin_pics, memo)
                        arm = f"proc_p{p_frac}_a{alpha}"
                        fold_means[arm][f"S2/{mouse}"][fold] = m
                        fold_vecs[arm][f"S2/{mouse}"][fold] = ocf
                        log(f"    S2/{mouse} {arm} OCF={m:.3f} Δ={m-m_sk:+.3f}")
                # Arm B
                L_c = arm_coral(Zq, pack["Zw_train"], P_tr)
                ocf, m = score_sinkhorn(L_c, classes, yt, S, bin_pics, memo)
                fold_means["coral_plus_sinkhorn"][f"S2/{mouse}"][fold] = m
                fold_vecs["coral_plus_sinkhorn"][f"S2/{mouse}"][fold] = ocf
                log(f"    S2/{mouse} coral_plus_sinkhorn OCF={m:.3f} Δ={m-m_sk:+.3f}")
            else:
                # frozen winners filled after F0 selection — placeholder skip here
                pass
        memo.save()
        if fold == 0:
            break  # select then run fold1

    def f0_delta(arm: str) -> float:
        ds = []
        for mouse in ("mice1", "mice2"):
            ds.append(
                fold_means[arm][f"S2/{mouse}"][0] - fold_means["sinkhorn_only"][f"S2/{mouse}"][0]
            )
        return float(np.mean(ds))

    best_proc = max(
        (f"proc_p{pf}_a{a}" for pf in P_FRAC_GRID for a in ALPHA_GRID),
        key=f0_delta,
    )
    # parse frozen α / p_frac
    # proc_p0.3_a0.5
    parts = best_proc.replace("proc_p", "").split("_a")
    best_pf, best_alpha = float(parts[0]), float(parts[1])
    log(f"fixed procrustes p_frac={best_pf} α={best_alpha} (F0 Δ={f0_delta(best_proc):+.3f})")
    log(f"coral F0 Δ={f0_delta('coral_plus_sinkhorn'):+.3f}")

    # Fold-1 frozen
    fold = 1
    log(f"=== FOLD {fold} ({TAG}) frozen ===")
    proto = build_fold_protocol(root, fold=fold)
    for mouse in ("mice1", "mice2"):
        log(f"  TRAIN exp10 MT {mouse}…")
        pack = build_pack(proto, mouse, targets, device)
        items = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        L, Zq, yt = features_s2(pack, items, device)
        P_sk = sinkhorn_knopp(L)
        classes, P_tr = pack["classes"], pack["P_tr"]

        ocf_sk, m_sk = score_sinkhorn(L, classes, yt, S, bin_pics, memo)
        fold_means["sinkhorn_only"][f"S2/{mouse}"][fold] = m_sk
        fold_vecs["sinkhorn_only"][f"S2/{mouse}"][fold] = ocf_sk
        log(f"    S2/{mouse} sinkhorn_only OCF={m_sk:.3f}")

        L2 = arm_procrustes(Zq, P_tr, P_sk, p_frac=best_pf, alpha=best_alpha)
        ocf, m = score_sinkhorn(L2, classes, yt, S, bin_pics, memo)
        fold_means[best_proc][f"S2/{mouse}"][fold] = m
        fold_vecs[best_proc][f"S2/{mouse}"][fold] = ocf
        log(f"    S2/{mouse} {best_proc} OCF={m:.3f} Δ={m-m_sk:+.3f}")

        L_c = arm_coral(Zq, pack["Zw_train"], P_tr)
        ocf, m = score_sinkhorn(L_c, classes, yt, S, bin_pics, memo)
        fold_means["coral_plus_sinkhorn"][f"S2/{mouse}"][fold] = m
        fold_vecs["coral_plus_sinkhorn"][f"S2/{mouse}"][fold] = ocf
        log(f"    S2/{mouse} coral_plus_sinkhorn OCF={m:.3f} Δ={m-m_sk:+.3f}")
    memo.save()

    def two_fold_row(arm_cand: str, slot: str) -> dict:
        b0 = fold_means["sinkhorn_only"][slot][0]
        b1 = fold_means["sinkhorn_only"][slot][1]
        c0 = fold_means[arm_cand][slot][0]
        c1 = fold_means[arm_cand][slot][1]
        base = 0.5 * (b0 + b1)
        cand = 0.5 * (c0 + c1)
        delta = cand - base
        d0, d1 = c0 - b0, c1 - b1
        vb = np.concatenate([fold_vecs["sinkhorn_only"][slot][0], fold_vecs["sinkhorn_only"][slot][1]])
        vc = np.concatenate([fold_vecs[arm_cand][slot][0], fold_vecs[arm_cand][slot][1]])
        z = float(paired_sample_bootstrap_z(vc, vb)["z"])
        keep = bool(delta >= 0.30 and z >= 2.5 and d0 > 0 and d1 > 0)
        disp = "procrustes_em" if arm_cand.startswith("proc_") else arm_cand
        return {
            "arm": disp,
            "arm_id": arm_cand,
            "slot": slot,
            "base_sinkhorn": base,
            "cand_ocf": cand,
            "delta": delta,
            "paired_z": z,
            "f0_delta": d0,
            "f1_delta": d1,
            "verdict": "KEEP" if keep else "KILL",
            "tag": TAG,
        }

    table = []
    for arm in (best_proc, "coral_plus_sinkhorn"):
        for mouse in ("mice1", "mice2"):
            table.append(two_fold_row(arm, f"S2/{mouse}"))

    # Implied additional Δ_EM over exp10_mt_s2_sinkhorn (already has sinkhorn S2)
    d_em_parts = []
    for mouse in ("mice1", "mice2"):
        rows_m = [r for r in table if r["slot"] == f"S2/{mouse}" and r["verdict"] == "KEEP"]
        d_em_parts.append(max(r["delta"] for r in rows_m) if rows_m else 0.0)
    delta_em = (d_em_parts[0] + d_em_parts[1]) / 6.0

    # sanity vs prior reported sinkhorn means
    sk_m1 = 0.5 * (
        fold_means["sinkhorn_only"]["S2/mice1"][0] + fold_means["sinkhorn_only"]["S2/mice1"][1]
    )
    sk_m2 = 0.5 * (
        fold_means["sinkhorn_only"]["S2/mice2"][0] + fold_means["sinkhorn_only"]["S2/mice2"][1]
    )

    summary = {
        "tag": TAG,
        "best_proc": best_proc,
        "best_p_frac": best_pf,
        "best_alpha": best_alpha,
        "sinkhorn_only_2fold": {"S2/mice1": sk_m1, "S2/mice2": sk_m2, "ref": REF_SK},
        "table": table,
        "delta_em_additional_over_s2_sinkhorn": delta_em,
        "allow_kaggle_submit": False,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print(f"\n=== {TAG} 2-Fold Val-S2 vs sinkhorn_only (τ={TAU_SK}) ===")
    print(f"sinkhorn_only 2-fold: S2/m1={sk_m1:.2f} (ref {REF_SK['S2/mice1']}), "
          f"S2/m2={sk_m2:.2f} (ref {REF_SK['S2/mice2']})")
    print(f"{'arm':22s} | {'slot':10s} | base_sk | cand | delta | z | f0Δ | f1Δ | verdict")
    for r in table:
        print(
            f"{r['arm']:22s} | {r['slot']:10s} | {r['base_sinkhorn']:6.2f} | {r['cand_ocf']:5.2f} | "
            f"{r['delta']:+5.2f} | {r['paired_z']:5.2f} | {r['f0_delta']:+5.2f} | {r['f1_delta']:+5.2f} | {r['verdict']}"
        )
    print(f"Implied additional Δ_EM over exp10_mt_s2_sinkhorn: {delta_em:+.3f}")
    print("ALLOW_KAGGLE_SUBMIT=False — no packaging")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
