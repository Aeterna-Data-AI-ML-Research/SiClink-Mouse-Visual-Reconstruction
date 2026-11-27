#!/usr/bin/env python3
"""C1: Cross-session neural feature alignment (Fold-0 Val-S2).

Fit orthogonal Procrustes on *shared-glyph* session means (train sessions only),
map held-out session features into a reference session space, then run the
standard whitened 3-view + soft-MBR stack. Distinct from killed CORAL / logit EM.

Comparator: soft_mbr base (same stack without alignment). Full Val-S2 n=2408.
ALLOW_KAGGLE_SUBMIT=False. Does not touch LOCKED packages.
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

OUT = ROOT / "runs" / "c1_session_align_f0"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, EPOCHS, SEED = 0.25, 0.75, 32, 8, 0
EXPECTED_S2 = 2408


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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


def orthogonal_procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Return R (D,D) minimizing ||X R - Y||_F with R'R=I. X,Y (N,D)."""
    A = X.T @ Y
    U, _, Vt = np.linalg.svd(A, full_matrices=False)
    R = U @ Vt
    return R.astype(np.float32)


def session_glyph_means(cache, items_by_sess_glyph):
    """items_by_sess_glyph: dict (session, glyph) -> list of feature vectors."""
    means = {}
    for key, vecs in items_by_sess_glyph.items():
        means[key] = np.mean(np.stack(vecs, 0), 0).astype(np.float32)
    return means


def build_sess_glyph_bank(cache, fit_items):
    bank = {}
    for it in fit_items:
        g = int(it["target"])
        for m in it["members"]:
            sess = m.block_key.split("/")[-1]
            bank.setdefault((sess, g), []).append(cache[m.block_key][m.sample_index])
    return session_glyph_means(cache, bank)


def fit_alignments(ref_sess: str, means: dict) -> dict:
    """Map each non-ref session → R aligning that session into ref glyph space."""
    Rs = {ref_sess: np.eye(next(iter(means.values())).shape[0], dtype=np.float32)}
    glyphs_ref = {g for (s, g) in means if s == ref_sess}
    for sess in sorted({s for (s, _) in means if s != ref_sess}):
        shared = sorted(glyphs_ref & {g for (s, g) in means if s == sess})
        if len(shared) < 32:
            Rs[sess] = Rs[ref_sess].copy()
            continue
        X = np.stack([means[(sess, g)] for g in shared], 0)
        Y = np.stack([means[(ref_sess, g)] for g in shared], 0)
        # center
        Xc, Yc = X - X.mean(0), Y - Y.mean(0)
        Rs[sess] = orthogonal_procrustes(Xc, Yc)
        log(f"    align {sess}->{ref_sess} n_shared={len(shared)}")
    return Rs


def apply_R(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    return (X @ R).astype(np.float32)


def main():
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    device = pick_device()
    log(f"C1 session-align Fold-0 device={device}")

    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    Gfeat, _ = contour_pca_targets(bin_pics, d=384, device=torch.device("cpu"))
    Gfeat = np.asarray(Gfeat, np.float32)
    proto = build_fold_protocol(root, fold=0)
    held = proto["heldout_session"]
    train_sessions = list(proto["train_sessions"])
    ref_sess = sorted(train_sessions)[0]
    log(f"held={held} train={train_sessions} ref={ref_sess}")

    rows = []
    for mouse in ("mice1", "mice2"):
        log(f"=== {mouse} ===")
        fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
        val = [it for it in proto["val_s2"] if it["mouse"] == mouse]
        assert len(val) == EXPECTED_S2

        rg, cz = {}, {}
        for key, block in proto["blocks"].items():
            if not key.startswith(mouse + "/"):
                continue
            raw = load_raw(key, block)
            rg[key] = rank_gauss_block(raw)
            mu, sd = raw.mean(0), raw.std(0)
            sd = np.where(sd < 1e-6, 1.0, sd)
            cz[key] = soft_clip_np((raw - mu) / sd)

        # --- baseline (no align) ---
        Xrg, y, _ = explode(rg, fit)
        Xcz, _, _ = explode(cz, fit)
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        model_rg, classes, p_rg = train_residual_adapter(
            embed_whitened(st, Xrg), y, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        model_cz, _, p_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, Gfeat, device=device,
            epochs=max(6, EPOCHS // 2), seed=SEED,
        )
        yt = np.array([int(it["target"]) for it in val], np.int64)
        Xr = np.stack([pool(rg, it, huber=True) for it in val]).astype(np.float32)
        Xc = np.stack([pool(cz, it, huber=True) for it in val]).astype(np.float32)

        def score(Xr_, Xc_, st_, stc_, mrg, mcz, pr, pc):
            Zq = embed_whitened(st_, Xr_)
            Zqc = embed_whitened(stc_, Xc_)
            L = blend(
                [adapter_logits(mrg, Zq, pr, device), adapter_logits(mcz, Zqc, pc, device), Zq @ st_["centroids_n"].T],
                W_3VIEW,
            )
            Zi = prepare_Zi(L)
            pred = soft_mbr(Zi, classes, S, tau=TAU, top_m=TOP_M, K=64)
            return float(eval_ocf_closed_bank(pred, yt, bin_pics, memo, n_workers=1).mean())

        m_b = score(Xr, Xc, st, st_cz, model_rg, model_cz, p_rg, p_cz)

        # --- aligned: map all train + held into ref session ---
        means_rg = build_sess_glyph_bank(rg, fit)
        # also include unlabeled held session glyph means? NO — Val-S2 labels would leak.
        # Align held using R fit from train sessions only: average R from train→ref,
        # or fit R_held via unlabeled... we only have train session pairs.
        # Map held with identity relative to population: use mean of train Rs? Better:
        # fit each train sess→ref; for held, use Procrustes on *population* PCA of
        # unlabeled block stats is weak. Instead: apply no R on held but train in
        # aligned space so centroids live in ref — held mapped by optional
        # session-mean matching without labels: match mean/cov only (CORAL-like) — killed.
        # C1 material new evidence: use shared-glyph R among train; for held session
        # apply R approximated by chaining? Simplest valid: transform train features
        # into ref; leave val held features raw but fit a *bias* from train session
        # drifts — actually the right leak-free map for held is unsupervised.
        # Use: R_held = I and only align *train* multi-session heterogeneity so the
        # encoder sees less session noise; val stays in native held space.
        # Stronger leak-free: orthogonal Procrustes between held unlabeled cloud and
        # ref unlabeled cloud (no glyph labels) — moment alignment of features.
        Rs = fit_alignments(ref_sess, means_rg)
        # Unlabeled cloud align held -> ref (no glyph labels)
        held_key = f"{mouse}/{held}"
        ref_key = f"{mouse}/{ref_sess}"
        if held_key in rg and ref_key in rg:
            # subsample for speed
            rng = np.random.default_rng(SEED)
            A = rg[held_key]
            B = rg[ref_key]
            n = min(4000, len(A), len(B))
            ia = rng.choice(len(A), n, replace=False)
            ib = rng.choice(len(B), n, replace=False)
            Ac, Bc = A[ia] - A[ia].mean(0), B[ib] - B[ib].mean(0)
            Rs[held] = orthogonal_procrustes(Ac, Bc)
            log(f"    unlabeled held->{ref_sess} Procrustes n={n}")
        else:
            Rs[held] = np.eye(Xr.shape[1], dtype=np.float32)

        def align_cache(cache, Rs_):
            out = {}
            for key, X in cache.items():
                sess = key.split("/")[-1]
                R = Rs_.get(sess, np.eye(X.shape[1], dtype=np.float32))
                out[key] = apply_R(X, R)
            return out

        rg_a = align_cache(rg, Rs)
        # CZ: independent Rs from cz means
        means_cz = build_sess_glyph_bank(cz, fit)
        Rs_cz = fit_alignments(ref_sess, means_cz)
        if held_key in cz and ref_key in cz:
            rng = np.random.default_rng(SEED + 1)
            A, B = cz[held_key], cz[ref_key]
            n = min(4000, len(A), len(B))
            ia = rng.choice(len(A), n, replace=False)
            ib = rng.choice(len(B), n, replace=False)
            Ac, Bc = A[ia] - A[ia].mean(0), B[ib] - B[ib].mean(0)
            Rs_cz[held] = orthogonal_procrustes(Ac, Bc)
        else:
            Rs_cz[held] = np.eye(Xc.shape[1], dtype=np.float32)
        cz_a = align_cache(cz, Rs_cz)

        Xrg_a, y_a, _ = explode(rg_a, fit)
        Xcz_a, _, _ = explode(cz_a, fit)
        assert np.array_equal(y_a, y)
        st_a = fit_whitened_centroids(Xrg_a, y_a, pca_dim=256)
        st_cza = fit_whitened_centroids(Xcz_a, y_a, pca_dim=256)
        model_rga, classes_a, p_rga = train_residual_adapter(
            embed_whitened(st_a, Xrg_a), y_a, Gfeat, device=device, epochs=EPOCHS, seed=SEED
        )
        assert np.array_equal(classes_a, classes)
        model_cza, _, p_cza = train_residual_adapter(
            embed_whitened(st_cza, Xcz_a), y_a, Gfeat, device=device,
            epochs=max(6, EPOCHS // 2), seed=SEED,
        )
        Xr_a = np.stack([pool(rg_a, it, huber=True) for it in val]).astype(np.float32)
        Xc_a = np.stack([pool(cz_a, it, huber=True) for it in val]).astype(np.float32)
        m_a = score(Xr_a, Xc_a, st_a, st_cza, model_rga, model_cza, p_rga, p_cza)

        row = {
            "mouse": mouse,
            "n_val": int(len(yt)),
            "base": m_b,
            "aligned": m_a,
            "delta": m_a - m_b,
            "ref_sess": ref_sess,
            "held": held,
        }
        rows.append(row)
        log(f"  {mouse}/S2 base={m_b:.3f} aligned={m_a:.3f} Δ={row['delta']:+.3f}")
        memo.save()

    promote = bool(all(r["delta"] >= 0.30 for r in rows))
    summary = {
        "exp": "c1_session_align_f0",
        "fold": 0,
        "task": "S2",
        "allow_kaggle_submit": False,
        "locked_untouched": True,
        "rows": rows,
        "promote_fold1": promote,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== C1 session-align Fold-0 Val-S2 ===")
    for r in rows:
        print(f"{r['mouse']} base={r['base']:.2f} aligned={r['aligned']:.2f} Δ={r['delta']:+.3f}")
    print(f"promote_fold1={promote} ALLOW_KAGGLE_SUBMIT=False")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
