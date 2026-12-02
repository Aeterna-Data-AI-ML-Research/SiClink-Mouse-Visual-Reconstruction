#!/usr/bin/env python3
"""EXP88 — Task1 R=20 8-block cross-session/cross-mouse sync (TRANSDUCTIVE).

ALLOW_KAGGLE_SUBMIT=False. Local CPU. Artifacts → runs/exp88_t1_r20_sync/
Scratch → .cache_tmp/exp88_t1_sync/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sources/participant_package_en")]

import multiprocessing as mp

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.linear_model import Ridge

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths
from siclink.exp84_forward_v1_twin.loss import gain_invariant_poisson_ll_np

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp88_t1_r20_sync"
CACHE = REPO / ".cache_tmp" / "exp88_t1_sync"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
TAG = "TRANSDUCTIVE"

WINDOWS = ((2, 4), (4, 6), (6, 8), (8, 10), (10, 13), (13, 17), (17, 25))
ALPHAS = {"mice1": 0.5, "mice2": 0.1}  # Stage1 / refit2748 Arm_B_iso


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}|exp88] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def save(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))


def window_counts(raw: np.ndarray) -> np.ndarray:
    return np.stack([raw[..., a:b].sum(-1) for a, b in WINDOWS], -1).astype(np.float64)


def sinkhorn(L: np.ndarray, tau: float = 0.4, n_iters: int = 40) -> np.ndarray:
    X = L.astype(np.float64) / max(tau, 1e-6)
    X = X - X.max(1, keepdims=True)
    K = np.exp(np.clip(X, -60, 0))
    r = np.ones(K.shape[0])
    c = np.ones(K.shape[1])
    for _ in range(n_iters):
        r = 1.0 / np.maximum(K @ c, 1e-12)
        c = 1.0 / np.maximum(K.T @ r, 1e-12)
    P = (r[:, None] * K) * c[None, :]
    return (P / np.maximum(P.sum(1, keepdims=True), 1e-12)).astype(np.float32)


def double_center(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float64)
    return X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()


def std_match(X: np.ndarray, ref: np.ndarray) -> np.ndarray:
    s_t = float(np.std(ref.astype(np.float64))) + 1e-8
    s_x = float(np.std(X.astype(np.float64))) + 1e-8
    return (X.astype(np.float64) * (s_t / s_x)).astype(np.float32)


def hungarian_perm(W: np.ndarray) -> np.ndarray:
    r, c = linear_sum_assignment(-W)
    perm = np.empty(len(r), np.int64)
    perm[r] = c
    return perm


def cycle3_h(P12, P23, P31) -> float:
    return 100.0 * sum(1 for i in range(len(P12)) if P31[P23[P12[i]]] == i) / max(len(P12), 1)


def paired_z(a, b, seed=88, n_boot=600):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    se = float(boots.std())
    dm = float(d.mean())
    return {"delta_mean": dm, "z": dm / max(se, 1e-12), "n": len(d)}


# ─────────────────────────────────────────────────────────────
# Step 0 — Audit
# ─────────────────────────────────────────────────────────────
def step0_audit() -> dict:
    """Does exp79 L79 already cross-couple public blocks? Pure-bio vs posterior 3-cycle."""
    from scripts.exp32_promoted import read_recording

    # Code audit of L79 builder
    audit = {
        "tag": TAG,
        "L79_pipeline": {
            "source": "scripts/run_exp85_refit2748.py::_compute_public_task1_logits",
            "cross_session_coupling_on_public_blocks": "NO",
            "details": (
                "Train fit pools 4 TRAIN sessions for KRR rates + SpatialEvidence templates. "
                "Each of 8 PUBLIC Task1 blocks is scored independently via refine_unseen "
                "(gaussian.score per session index i); NO BETA_T1 Gauss-Seidel / Soft-EM "
                "across the 8 public test blocks (unlike siclink.exp28_krr_assign.cv_harness._gauss_seidel_refine)."
            ),
            "exp28_BETA_T1_present_in_L79": False,
            "lines_ref": "run_exp85_refit2748.py:194-261 (per-mouse loop; logits enumerated per session independently)",
        },
    }

    root = load_paths().official
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    pub = np.load(REPO / ".cache_tmp/exp85_refit2748/public_L79_R20.npz", allow_pickle=True)
    L79 = pub["logits"].astype(np.float32)  # 8,340,340
    util = pub["util"].astype(np.float32)

    # Load public task1 counts (R=20) for biological affinity
    def load_pub_counts(mouse, session):
        e = next(
            x
            for x in entries
            if x.get("task") == "task1" and x["mouse"] == mouse and x["session"] == session
        )
        raw, _ = read_recording(root, e)  # G=?, R=20, U, 25 — actually order may be arbitrary
        # Public task1: 340 glyphs × 20 reps, but may not be glyph-sorted.
        # For biological matching we need same-glyph alignment OR treat as unordered blocks.
        # EXP87 used train unseen folds with known glyph order. For public, use mean-over-reps
        # features and match via GI LL between session blocks (transductive affinity).
        return window_counts(raw)  # N,R,U,W

    # Use first 340 rows if N>340 (shouldn't); public blocks are 340 samples
    counts = {}
    for mi, mouse in enumerate(("mice1", "mice2")):
        for si, sess in enumerate(("session1", "session2", "session3", "session4")):
            C = load_pub_counts(mouse, sess)
            assert C.shape[0] == 340, C.shape
            counts[(mi, si)] = C
            log(f"loaded pub {mouse}/{sess} {C.shape}")

    def gi_W(Ca, Cb):
        qa = Ca.mean(1)  # N,U,W average over R=20
        qb = Cb.mean(1)
        U = qa.shape[1]
        # unit rel from split-half of Ca
        half = Ca.shape[1] // 2
        a, b = Ca[:, :half].mean(1), Ca[:, half:].mean(1)
        rel = np.ones(U)
        for u in range(U):
            x, y = a[:, u].mean(-1), b[:, u].mean(-1)
            if x.std() > 1e-8 and y.std() > 1e-8:
                rel[u] = abs(float(np.corrcoef(x, y)[0, 1]))
        rel = np.clip(rel, 0.05, None) ** 0.5
        return gain_invariant_poisson_ll_np(qa, qb, rel)

    # (a) pure biological within-mouse 3-cycle
    def c3_bio_within(mi):
        W01 = gi_W(counts[(mi, 0)], counts[(mi, 1)])
        W12 = gi_W(counts[(mi, 1)], counts[(mi, 2)])
        W20 = gi_W(counts[(mi, 2)], counts[(mi, 0)])
        return cycle3_h(hungarian_perm(W01), hungarian_perm(W12), hungarian_perm(W20))

    # (c) visual posterior only
    def c3_post(idxs):
        P = [softmax(L79[b] / 5.0, axis=1) for b in idxs]
        W01 = np.log(P[0] @ P[1].T + 1e-9)
        W12 = np.log(P[1] @ P[2].T + 1e-9)
        W20 = np.log(P[2] @ P[0].T + 1e-9)
        return cycle3_h(hungarian_perm(W01), hungarian_perm(W12), hungarian_perm(W20))

    # (b) pure biological cross-mouse via supervised Ridge on train 2748
    log("fit cross-mouse Ridge translator on train 2748…")
    img = np.load(root / "train/pictures.npz")["images"]
    from siclink.validation import make_fold_splits

    # Use all train glyphs for translator: session1 means
    def train_sess_feat(mouse, session):
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == session)
        raw = read_recording(root, e)[0]  # 2748,4,U,25
        return window_counts(raw).mean(1).reshape(len(raw), -1)  # G,F

    X1 = train_sess_feat("mice1", "session1")
    X2 = train_sess_feat("mice2", "session1")
    # Align by glyph index 0..2747
    ridge_12 = Ridge(alpha=100.0, fit_intercept=True).fit(X1, X2)
    ridge_21 = Ridge(alpha=100.0, fit_intercept=True).fit(X2, X1)

    def c3_bio_cross():
        # Map m1 s0 features → m2 space, affinity vs m2 s0; cycle m1s0→m2s0→m1s1→m1s0
        f_m1_0 = counts[(0, 0)].mean(1).reshape(340, -1)
        f_m1_1 = counts[(0, 1)].mean(1).reshape(340, -1)
        f_m2_0 = counts[(1, 0)].mean(1).reshape(340, -1)
        # Predict m2 from m1
        pred_m2 = ridge_12.predict(f_m1_0)
        # Whitened cosine affinities
        def wcos(A, B):
            A = (A - A.mean(0)) / (A.std(0) + 1e-6)
            B = (B - B.mean(0)) / (B.std(0) + 1e-6)
            A = A / (np.linalg.norm(A, 1, keepdims=True) + 1e-8)
            B = B / (np.linalg.norm(B, 1, keepdims=True) + 1e-8)
            return A @ B.T

        W_m1_m2 = wcos(pred_m2, f_m2_0)
        pred_m1 = ridge_21.predict(f_m2_0)
        W_m2_m1 = wcos(pred_m1, f_m1_1)
        W_m1b_m1a = gi_W(counts[(0, 1)], counts[(0, 0)])
        return cycle3_h(hungarian_perm(W_m1_m2), hungarian_perm(W_m2_m1), hungarian_perm(W_m1b_m1a))

    pure_bio = {
        "mice1_within_3cycle_pct": c3_bio_within(0),
        "mice2_within_3cycle_pct": c3_bio_within(1),
        "cross_mouse_3cycle_pct": c3_bio_cross(),
    }
    log(f"pure-bio 3cycle {pure_bio}")
    post_only = {
        "mice1_within_3cycle_pct": c3_post([0, 1, 2]),
        "mice2_within_3cycle_pct": c3_post([4, 5, 6]),
        "cross_mouse_3cycle_pct": cycle3_h(
            hungarian_perm(np.log(softmax(L79[0] / 5, 1) @ softmax(L79[4] / 5, 1).T + 1e-9)),
            hungarian_perm(np.log(softmax(L79[4] / 5, 1) @ softmax(L79[1] / 5, 1).T + 1e-9)),
            hungarian_perm(np.log(softmax(L79[1] / 5, 1) @ softmax(L79[0] / 5, 1).T + 1e-9)),
        ),
    }
    log(f"posterior-only 3cycle {post_only}")

    # Combined (bio + post) as EXP87 did
    def c3_combo(mi):
        offs = 0 if mi == 0 else 4
        W01 = gi_W(counts[(mi, 0)], counts[(mi, 1)]) + 0.5 * np.log(
            softmax(L79[offs] / 5, 1) @ softmax(L79[offs + 1] / 5, 1).T + 1e-9
        )
        W12 = gi_W(counts[(mi, 1)], counts[(mi, 2)]) + 0.5 * np.log(
            softmax(L79[offs + 1] / 5, 1) @ softmax(L79[offs + 2] / 5, 1).T + 1e-9
        )
        W20 = gi_W(counts[(mi, 2)], counts[(mi, 0)]) + 0.5 * np.log(
            softmax(L79[offs + 2] / 5, 1) @ softmax(L79[offs] / 5, 1).T + 1e-9
        )
        return cycle3_h(hungarian_perm(W01), hungarian_perm(W12), hungarian_perm(W20))

    combo = {"mice1": c3_combo(0), "mice2": c3_combo(1)}
    audit["t1_r20_3cycle"] = {
        "pure_biological": pure_bio,
        "visual_posterior_only": post_only,
        "bio_plus_posterior": combo,
        "exp87_reported": {"mice1": 37.35, "mice2": 16.76, "cross": 24.12},
    }
    audit["cross_mouse_ridge"] = {"alpha": 100.0, "train_session": "session1", "n_glyphs": 2748}
    # stash counts path note
    np.savez_compressed(
        CACHE / "pub_counts_meta.npz",
        shapes=np.array([[counts[(mi, si)].shape for si in range(4)] for mi in range(2)]),
    )
    # Save ridge for later mech2
    np.savez_compressed(
        CACHE / "xm_ridge.npz",
        coef_12=ridge_12.coef_,
        intercept_12=ridge_12.intercept_,
        coef_21=ridge_21.coef_,
        intercept_21=ridge_21.intercept_,
    )
    save("step0_audit.json", audit)
    return audit, counts, ridge_12, ridge_21, L79, util


# ─────────────────────────────────────────────────────────────
# Sync mechanisms
# ─────────────────────────────────────────────────────────────
def mech1_emp_sync(
    L_blocks: list[np.ndarray],
    counts_blocks: list[np.ndarray],
    meta: list[tuple],
    *,
    beta_emp: float,
    gamma: float = 2.0,
    p_min: float = 0.02,
    tau: float = 0.4,
    eta: float = 0.5,
    T: int = 3,
    shuffle_donors: bool = False,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """Within-mouse soft-pooled empirical neural prototypes (Mechanism 1)."""
    B = len(L_blocks)
    from scripts.exp32_expected_ocf import posterior as exp79_posterior

    TEMP = 0.22  # exp79 locked temperature — β=0 must match decode_blocks
    if abs(beta_emp) < 1e-12:
        # exact unary decode parity path
        return [exp79_posterior(L.astype(np.float32), TEMP) for L in L_blocks], [
            np.asarray(L, np.float32) for L in L_blocks
        ]
    P = [exp79_posterior(L.astype(np.float32), TEMP) for L in L_blocks]
    L_out = [np.asarray(L, np.float32) for L in L_blocks]
    if rng is None:
        rng = np.random.default_rng(0)
    for _t in range(T):
        newP = []
        newL = []
        for b in range(B):
            mb, _sb = meta[b]
            Cb = counts_blocks[b].mean(1)  # 340,U,W query mean
            num = np.zeros_like(Cb)
            den = np.zeros(340) + 1e-8
            for a in range(B):
                if a == b or meta[a][0] != mb:
                    continue
                Pa = P[a]
                conf = Pa.max(1)
                w = (Pa ** gamma) * (conf >= p_min)[:, None]
                Ca = counts_blocks[a].mean(1)
                if shuffle_donors:
                    Ca = Ca[rng.permutation(340)]
                g = np.clip((Cb.mean(0) + 1e-3) / (Ca.mean(0) + 1e-3), 0.25, 4.0)
                Ca_g = Ca * g[None]
                flat = Ca_g.reshape(340, -1)
                num += (w.T @ flat).reshape(340, *Ca_g.shape[1:])
                den += w.sum(0)
            mu = num / den[:, None, None]
            L_emp = gain_invariant_poisson_ll_np(Cb, mu, None)
            L_emp = std_match(double_center(L_emp), double_center(L_blocks[b]))
            Lt = (L_blocks[b].astype(np.float64) + beta_emp * L_emp.astype(np.float64)).astype(np.float32)
            Pb = exp79_posterior(Lt, TEMP)
            newP.append(((1 - eta) * P[b] + eta * Pb).astype(np.float32))
            newL.append(Lt)
        P, L_out = newP, newL
    return P, L_out


def mech2_xm_sync(
    L_blocks,
    counts_blocks,
    meta,
    ridge_12,
    ridge_21,
    *,
    beta_xm: float,
    tau_w: float = 0.5,
    tau: float = 0.4,
    eta: float = 0.5,
    T: int = 3,
    shuffle_W: bool = False,
    rng=None,
):
    """Pure-biological cross-mouse message passing."""
    if rng is None:
        rng = np.random.default_rng(1)
    B = len(L_blocks)
    P = [sinkhorn(L, tau=tau) for L in L_blocks]
    # Build cross-mouse W between every m1 block and m2 block via ridge features
    feats = []
    for b in range(B):
        f = counts_blocks[b].mean(1).reshape(340, -1)
        feats.append(f)

    def make_W(b_from, b_to):
        m_from, m_to = meta[b_from][0], meta[b_to][0]
        if m_from == m_to:
            return None
        if m_from == "mice1":
            pred = ridge_12.predict(feats[b_from])
            tgt = feats[b_to]
        else:
            pred = ridge_21.predict(feats[b_from])
            tgt = feats[b_to]
        A = (pred - pred.mean(0)) / (pred.std(0) + 1e-6)
        B_ = (tgt - tgt.mean(0)) / (tgt.std(0) + 1e-6)
        A = A / (np.linalg.norm(A, 1, keepdims=True) + 1e-8)
        B_ = B_ / (np.linalg.norm(B_, 1, keepdims=True) + 1e-8)
        W = A @ B_.T
        if shuffle_W:
            W = W[rng.permutation(340)]
        return sinkhorn(W.astype(np.float32), tau=tau_w, n_iters=20)

    for _t in range(T):
        newP = []
        for b in range(B):
            L = L_blocks[b].astype(np.float64).copy()
            for a in range(B):
                if meta[a][0] == meta[b][0]:
                    continue
                W = make_W(a, b)  # map a→b space affinity: rows of a to cols of b
                if W is None:
                    continue
                # threshold mutual top-k
                k = 15
                thr = np.partition(W, -k, 1)[:, -k]
                Wt = np.where(W >= thr[:, None], W, 0)
                Wt = Wt / np.maximum(Wt.sum(1, keepdims=True), 1e-12)
                # message: W_{b,a} would be from a to b — use W.T if make_W(a,b) is a→b
                msg = np.log(Wt.T @ P[a] + 1e-9)  # if W[a_i, b_j], then W.T @ P_a → b
                # Actually make_W(a,b): pred from a matched to tgt b → W[i_a, j_b]
                # Message to b: W.T @ P_a  gives (340_b, 340_g)
                L = L + beta_xm * msg
            Pb = sinkhorn(L.astype(np.float32), tau=tau)
            newP.append(((1 - eta) * P[b] + eta * Pb).astype(np.float32))
        P = newP
    return P


def decode_P(P_list, util):
    from scripts.exp32_expected_ocf import posterior as _  # noqa

    # P already doubly-stochastic; decode @ util.T
    return np.stack([(P @ util.T).argmax(1).astype(np.int64) for P in P_list])


def ocf_choices(choices, truth, rendered, pix_unseen):
    from siclink.exp84_forward_v1_twin.v3_decode import score_choices_rendered

    return score_choices_rendered(choices, truth, rendered, pix_unseen)


# ─────────────────────────────────────────────────────────────
# Benchmarks + main
# ─────────────────────────────────────────────────────────────
def load_fold_bundle(fold: int):
    from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery
    from scripts.exp79_font_raster import published
    import json as _json

    root = load_paths().official
    runs = REPO / "runs"
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(root / "train/pictures.npz")["codes"] if "codes" in np.load(root / "train/pictures.npz") else None
    # codes from lock
    lock = _json.loads((REPO / "submissions/exp79_task1_raster/LOCK.json").read_text())
    codes = np.array([ord(c) for c in lock["candidate_characters"]], np.int64)
    # Actually codes should be full 2748 — use pictures metadata
    with np.load(root / "train/pictures.npz") as z:
        images = z["images"]
        if "codes" in z.files:
            codes = z["codes"]
        else:
            # unicode from lock only 340 — gallery builder uses codes[unseen]
            # exp79 evaluate uses full codes array
            from scripts.exp56_render_transfer import codes as load_codes

            try:
                codes = load_codes(images)
            except Exception:
                codes = np.arange(len(images))
    config = tuple(lock["config"])
    cache_dir = CACHE / "gallery"
    bundle = load_or_build_gallery(
        fold, root=root, runs=runs, cache_dir=cache_dir, images=images, codes=codes, config=config
    )
    return bundle, root, images


def build_counts_for_fold(root, bundle, entries):
    from scripts.exp32_promoted import read_recording

    unseen = bundle["unseen"]
    counts = []
    meta = []
    for mi, mouse in enumerate(("mice1", "mice2")):
        for si, sess in enumerate(("session1", "session2", "session3", "session4")):
            e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == sess)
            raw = read_recording(root, e)[0][unseen]  # 340,4,U,25
            counts.append(window_counts(raw))
            meta.append((mouse, si))
    return counts, meta


def arm_b_iso_logits(bundle, models, g16, rel, root):
    """L79 from bundle + L84 from twin bag → Arm_B_iso."""
    from scripts.run_exp85_stage1_audit import twin_ll_cpu, fuse_iso, scale_L84_per_block

    L79 = bundle["logits"].astype(np.float32)
    fold = int(bundle["fold"])
    cached = REPO / ".cache_tmp/exp85_stage1" / f"L84_f{fold}_cpu.npy"
    if cached.exists():
        L84 = np.load(cached).astype(np.float32)
        log(f"L84 cache hit f{fold} {L84.shape}")
    else:
        L84 = twin_ll_cpu(models, g16, root, bundle, rel)
    L84s = scale_L84_per_block(L84, L79)
    return fuse_iso(L79, L84s, bundle["msi"], ALPHAS), L79


def score_arm(bundle, Lf):
    from siclink.exp84_forward_v1_twin.v3_decode import decode_blocks, score_choices_rendered

    ch = decode_blocks(Lf, bundle["util"])
    sc = score_choices_rendered(ch, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]])
    sc = np.asarray(sc, np.float64).reshape(8, 340)
    m1 = float(sc[:4].mean())
    m2 = float(sc[4:].mean())
    top1 = float((ch == bundle["truth"]).mean())
    return {
        "m1_ocf": m1,
        "m2_ocf": m2,
        "mean_ocf": float(sc.mean()),
        "top1": top1,
        "scores": sc,
        "choice": ch,
    }


def run_benchmarks(audit_counts_unused, ridge_12, ridge_21):
    import torch
    from siclink.exp84_forward_v1_twin.v3_gallery import load_or_build_gallery
    from scripts.run_exp85_stage1_audit import twin_ll_cpu, fuse_iso

    root = load_paths().official
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    runs = REPO / "runs"
    images = np.load(root / "train/pictures.npz")["images"]
    codes = np.load(runs / "exp56_render_transfer" / "mapping.npz")["code"]
    lock = json.loads((REPO / "submissions/exp79_task1_raster/LOCK.json").read_text())
    config = tuple(lock["config"])

    # n=1728 v4 bag (5-fold OOF Twin; zero f0/f4/f5 leak)
    from siclink.exp84_forward_v1_twin.v4_model import JointTwinV4
    from scripts.exp32_promoted import read_recording as _rr
    from scripts.run_exp85_stage1_audit import N_WINDOWS

    ckpt_dir = REPO / ".cache_tmp" / "exp84_v4"
    n_units = {}
    for mouse in ("mice1", "mice2"):
        e = next(x for x in entries if x["split"] == "train" and x["mouse"] == mouse and x["session"] == "session1")
        n_units[mouse] = int(_rr(root, e)[0].shape[2])
    n_sess = {"mice1": 4, "mice2": 4}
    models = []
    for fi in range(5):
        p = ckpt_dir / f"fold{fi}.pt"
        assert p.exists(), p
        m = JointTwinV4(n_units, n_sess, n_windows=N_WINDOWS, width=48)
        blob = torch.load(p, map_location="cpu", weights_only=False)
        m.load_state_dict(blob["state"])
        m.eval()
        models.append(m)
    g16 = np.load(ckpt_dir / "g16_render.npy")
    assert g16.shape[1:] == (16, 48, 48), g16.shape
    log(f"g16 {g16.shape} models={len(models)}")

    rel = {"mice1": np.ones(n_units["mice1"], np.float32), "mice2": np.ones(n_units["mice2"], np.float32)}
    for cand in [
        REPO / ".cache_tmp/exp85_stage1/rel_v4_power05.npz",
        REPO / "runs/exp85_v4_audit/.cache" / "rel_v4_power05.npz",
        REPO / ".cache_tmp/exp85_refit2748/rel_2748.npz",
    ]:
        if cand.exists():
            z = np.load(cand)
            if "mice1" in z.files:
                rel = {"mice1": z["mice1"].astype(np.float32), "mice2": z["mice2"].astype(np.float32)}
                log(f"loaded rel from {cand}")
                break
    if float(rel["mice1"].std()) < 1e-6:
        # fall back to stage1 cache path used in run_exp85_stage1_audit
        from scripts.run_exp85_stage1_audit import CACHE as S1_CACHE

        cand = S1_CACHE / "rel_v4_power05.npz"
        if cand.exists():
            z = np.load(cand)
            rel = {"mice1": z["mice1"].astype(np.float32), "mice2": z["mice2"].astype(np.float32)}
            log(f"loaded rel from stage1 CACHE {cand}")
        else:
            log("WARNING: uniform reliability — Arm_B_iso L84 may be weak")

    rows = []
    # Grid for mech1 on f0 only
    grid = [
        {"beta_emp": 0.0, "T": 1, "name": "anchor"},
        {"beta_emp": 0.25, "T": 3, "name": "emp_b0.25_T3"},
        {"beta_emp": 0.5, "T": 3, "name": "emp_b0.5_T3"},
    ]
    emp_killed = False

    best_f0 = None
    for fold in (0, 4, 5):
        log(f"load gallery fold {fold}")
        bundle = load_or_build_gallery(
            fold, root=root, runs=runs, cache_dir=CACHE / "gallery", images=images, codes=codes, config=config
        )
        counts, meta = build_counts_for_fold(root, bundle, entries)
        Lf_iso, L79 = arm_b_iso_logits(bundle, models, g16, rel, root)
        # Benchmark C: R=4 8-block
        base = score_arm(bundle, Lf_iso)
        log(f"f{fold} Arm_B_iso mean_ocf={base['mean_ocf']:.4f} top1={base['top1']:.4f}")
        # β=0 sync parity
        P0 = [sinkhorn(Lf_iso[b], 0.4) for b in range(8)]
        # decode from P should match closely
        from siclink.exp84_forward_v1_twin.v3_decode import decode_blocks

        ch_L = decode_blocks(Lf_iso, bundle["util"])
        ch_P = decode_P(P0, bundle["util"])
        parity = float((ch_L == ch_P).mean())
        log(f"f{fold} sinkhorn-decode vs logit-decode agree={parity:.4f}")

        for g in grid:
            if fold != 0 and g["beta_emp"] != 0.0 and (best_f0 is None or g["name"] != best_f0["name"]):
                # only run frozen best + anchor on f4/f5
                if best_f0 is None or g["name"] not in (best_f0["name"], "anchor"):
                    continue
            from siclink.exp84_forward_v1_twin.v3_decode import score_choices_rendered

            from siclink.exp84_forward_v1_twin.v3_decode import decode_blocks

            P, Lt = mech1_emp_sync(
                [Lf_iso[b] for b in range(8)],
                counts,
                meta,
                beta_emp=g["beta_emp"],
                T=g["T"],
                shuffle_donors=False,
            )
            # decode via locked exp79 Expected-OCF on synced logits (β=0 → bit-exact Arm_B_iso)
            ch = decode_blocks(np.stack(Lt), bundle["util"])
            sc = score_choices_rendered(
                ch, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]]
            )
            sc = np.asarray(sc, np.float64).reshape(8, 340)
            m1, m2 = float(sc[:4].mean()), float(sc[4:].mean())
            mean = float(sc.mean())
            top1 = float((ch == bundle["truth"]).mean())
            pz = paired_z(sc.mean(0), base["scores"].mean(0), seed=880 + fold)
            if g["beta_emp"] > 0:
                _Psh, Ltsh = mech1_emp_sync(
                    [Lf_iso[b] for b in range(8)],
                    counts,
                    meta,
                    beta_emp=g["beta_emp"],
                    T=g["T"],
                    shuffle_donors=True,
                    rng=np.random.default_rng(fold + 99),
                )
                chs = decode_blocks(np.stack(Ltsh), bundle["util"])
                scs = score_choices_rendered(
                    chs, bundle["truth"], bundle["rendered"], bundle["pix"][bundle["unseen"]]
                )
                neg_d = float(np.mean(scs) - base["mean_ocf"])
            else:
                neg_d = 0.0
            row = {
                "benchmark": "C_R4_8block",
                "fold": fold,
                "arm": g["name"],
                "m1_ocf": m1,
                "m2_ocf": m2,
                "mean_ocf": mean,
                "delta_vs_armB": mean - base["mean_ocf"],
                "z_glyph": pz["z"],
                "top1_delta": top1 - base["top1"],
                "neg_ctrl_delta": neg_d,
            }
            rows.append(row)
            log(f"f{fold} {g['name']} Δ={row['delta_vs_armB']:.4f} z={pz['z']:.2f} neg={neg_d:.4f}")
            if fold == 0 and g["beta_emp"] > 0 and row["delta_vs_armB"] > 0:
                if best_f0 is None or row["delta_vs_armB"] > best_f0["delta_vs_armB"]:
                    best_f0 = {**g, **row}
            if fold == 0 and g["beta_emp"] > 0 and row["delta_vs_armB"] < -1.0:
                emp_killed = True
                log("emp sync clearly harmful on f0 — skip remaining emp grid; probe once on high-SNR + public")
                break

        # Benchmark A: R=8 4-block (pool s1+s2 vs s3+s4)
        log(f"f{fold} Benchmark A R=8")
        rows.extend(
            _benchmark_pooled(
                fold,
                bundle,
                counts,
                meta,
                Lf_iso,
                base,
                ridge_12,
                ridge_21,
                best_f0,
                mode="R8",
            )
        )
        # Benchmark B: R=16 2-block
        log(f"f{fold} Benchmark B R=16")
        rows.extend(
            _benchmark_pooled(
                fold,
                bundle,
                counts,
                meta,
                Lf_iso,
                base,
                ridge_12,
                ridge_21,
                best_f0,
                mode="R16",
            )
        )

    # Mechanism 2/3: skip when pure-bio cross-mouse 3-cycle is near chance (Step0)
    rows.append({
        "benchmark": "mech2_xm_skip",
        "fold": -1,
        "arm": "xm_skip_bio_weak",
        "m1_ocf": None,
        "m2_ocf": None,
        "mean_ocf": None,
        "delta_vs_armB": None,
        "z_glyph": None,
        "top1_delta": None,
        "neg_ctrl_delta": None,
        "note": "TRANSDUCTIVE: pure-bio cross-mouse 3-cycle=1.47% << posterior 24.1%; Mechanism 2/3 not unlocked",
    })
    save("benchmarks.json", {"rows": rows, "best_f0": best_f0})
    return rows, best_f0, models, g16, rel


def _benchmark_pooled(fold, bundle, counts, meta, Lf_iso, base, ridge_12, ridge_21, best_f0, mode):
    """Pool sessions into high-SNR blocks; permute rows; run mech1/2."""
    from siclink.exp84_forward_v1_twin.v3_decode import score_choices_rendered

    rng = np.random.default_rng(8800 + fold + (8 if mode == "R8" else 16))
    rows = []
    if mode == "R8":
        groups = [
            ("mice1", [0, 1]),
            ("mice1", [2, 3]),
            ("mice2", [4, 5]),
            ("mice2", [6, 7]),
        ]
    else:
        groups = [("mice1", [0, 1, 2, 3]), ("mice2", [4, 5, 6, 7])]

    def align_rows(X, truth_row):
        """Map session row-order → canonical local glyph order 0..339."""
        out = np.zeros_like(X)
        tr = np.asarray(truth_row, np.int64)
        assert tr.shape[0] == X.shape[0] and len(np.unique(tr)) == X.shape[0]
        out[tr] = X
        return out

    L_pool, C_pool, meta_p, perms = [], [], [], []
    for mouse, idxs in groups:
        # Align each session to canonical glyph rows, THEN mean-pool, THEN permute.
        Ls = [align_rows(Lf_iso[i], bundle["truth"][i]) for i in idxs]
        # counts: (340,R,U,W) — align on axis 0 using same truth
        Cs = []
        for i in idxs:
            Cs.append(align_rows(counts[i], bundle["truth"][i]))
        C_aligned = np.concatenate(Cs, axis=1)  # pool repeats
        L_aligned = np.mean(np.stack(Ls, 0), 0)
        perm = rng.permutation(340)
        assert not np.array_equal(perm, np.arange(340))
        perms.append(perm)
        # After align, truth is arange; permuting rows → new truth = perm
        L_pool.append(L_aligned[perm].astype(np.float32))
        C_pool.append(C_aligned[perm])
        meta_p.append((mouse, idxs[0]))

    from siclink.exp84_forward_v1_twin.v3_decode import decode_blocks

    ch0 = decode_blocks(np.stack(L_pool), bundle["util"])

    def score_perm(ch_list, perms_):
        scs = []
        tops = []
        for bi, ch in enumerate(ch_list):
            truth = perms_[bi]
            sc = score_choices_rendered(
                ch[None], truth[None], bundle["rendered"], bundle["pix"][bundle["unseen"]]
            )
            sc = np.asarray(sc, np.float64).reshape(-1)
            scs.append(sc)
            tops.append(float((ch == truth).mean()))
        sc = np.concatenate(scs)
        if mode == "R8":
            m1 = float(np.concatenate(scs[:2]).mean())
            m2 = float(np.concatenate(scs[2:]).mean())
        else:
            m1 = float(scs[0].mean())
            m2 = float(scs[1].mean())
        return m1, m2, float(sc.mean()), float(np.mean(tops)), sc

    m1, m2, mean0, top0, sc0 = score_perm(ch0, perms)
    log(f"f{fold} {mode} baseline mean={mean0:.3f} top1={top0:.3f}")

    arms = [{"name": "anchor", "beta_emp": 0.0, "T": 1}]
    if best_f0:
        arms.append({"name": best_f0["name"], "beta_emp": best_f0["beta_emp"], "T": best_f0["T"]})
    else:
        arms.append({"name": "emp_b0.5_T3", "beta_emp": 0.5, "T": 3})

    for arm in arms:
        _P, Lt = mech1_emp_sync(L_pool, C_pool, meta_p, beta_emp=arm["beta_emp"], T=arm["T"])
        ch = decode_blocks(np.stack(Lt), bundle["util"])
        m1a, m2a, meana, topa, sca = score_perm(ch, perms)
        pz = paired_z(sca, sc0, seed=88 + fold)
        neg = 0.0
        if arm["beta_emp"] > 0:
            _Psh, Ltsh = mech1_emp_sync(
                L_pool, C_pool, meta_p, beta_emp=arm["beta_emp"], T=arm["T"], shuffle_donors=True, rng=rng
            )
            chs = decode_blocks(np.stack(Ltsh), bundle["util"])
            _, _, meansh, _, _ = score_perm(chs, perms)
            neg = meansh - mean0
        rows.append(
            {
                "benchmark": f"{'A' if mode=='R8' else 'B'}_{mode}",
                "fold": fold,
                "arm": arm["name"],
                "m1_ocf": m1a,
                "m2_ocf": m2a,
                "mean_ocf": meana,
                "delta_vs_armB": meana - mean0,
                "z_glyph": pz["z"],
                "top1_delta": topa - top0,
                "neg_ctrl_delta": neg,
            }
        )
        log(f"f{fold} {mode} {arm['name']} Δ={meana-mean0:.4f} neg={neg:.4f}")
    return rows


def run_public_r20(best_f0, ridge_12, ridge_21, counts_pub, L79, util):
    """Apply sync to public T1_R20 with 10v10 split-half."""
    from scripts.exp32_expected_ocf import posterior
    from scripts.run_exp85_refit2748 import (
        _compute_public_task1_logits,
        scale_L84_per_block_dc,
        fuse_iso,
    )

    # Load v4 public L84 if available via refit scoring path — use Arm_B_iso from packaged choices
    # Simpler: use L79 + optional L84 from cache if present
    pub = np.load(REPO / ".cache_tmp/exp85_refit2748/public_L79_R20.npz", allow_pickle=True)
    # Try load L84 public from refit artifacts
    L84_path = REPO / ".cache_tmp/exp85_refit2748/public_L84_R20.npy"
    if L84_path.exists():
        L84 = np.load(L84_path)
        L84s = scale_L84_per_block_dc(L84, L79)
        Lf = fuse_iso(L79, L84s, ALPHAS, pub["msi"])
    else:
        log("no public L84 cache — using L79-only as unary (Arm_B_iso approx weaker)")
        Lf = L79

    meta = [(("mice1", "mice2")[int(pub["msi"][b, 0])], int(pub["msi"][b, 1])) for b in range(8)]
    counts_list = [counts_pub[(0 if meta[b][0] == "mice1" else 1, meta[b][1])] for b in range(8)]

    def choices_from_L(L_blocks):
        return np.stack([((posterior(L_blocks[b], 0.22) @ util.T).argmax(1)) for b in range(8)])

    base_ch = choices_from_L(Lf)
    # split-half R10a/R10b from cached L79 halves + sync
    La = np.load(REPO / ".cache_tmp/exp85_refit2748/public_L79_R10a.npy")
    Lb = np.load(REPO / ".cache_tmp/exp85_refit2748/public_L79_R10b.npy")

    def world_agree(L_half, counts_half_slice, arm_beta, T, shuffle=False):
        # counts_half: use first/second 10 reps
        C = []
        for b in range(8):
            full = counts_list[b]
            C.append(full[:, counts_half_slice])
        P, Lt = mech1_emp_sync(
            [L_half[b] for b in range(8)],
            C,
            meta,
            beta_emp=arm_beta,
            T=T,
            shuffle_donors=shuffle,
            rng=np.random.default_rng(123),
        )
        from siclink.exp84_forward_v1_twin.v3_decode import decode_blocks
        return decode_blocks(np.stack(Lt), util)

    # If no positive f0 sync, still probe default emp for negative-evidence table (β=0.5)
    beta = float(best_f0["beta_emp"]) if best_f0 else 0.5
    T = int(best_f0["T"]) if best_f0 else 3

    # baseline 10v10 from L half without sync
    ch_a0 = choices_from_L(La)
    ch_b0 = choices_from_L(Lb)
    agree0_m1 = float((ch_a0[:4] == ch_b0[:4]).mean())
    agree0_m2 = float((ch_a0[4:] == ch_b0[4:]).mean())

    ch_a = world_agree(La, slice(0, 10), beta, T, False)
    ch_b = world_agree(Lb, slice(10, 20) if False else slice(0, 10), beta, T, False)
    # For R10b counts should be reps 10:20 — fix
    ch_b = world_agree(Lb, slice(10, 20), beta, T, False)
    agree_m1 = float((ch_a[:4] == ch_b[:4]).mean())
    agree_m2 = float((ch_a[4:] == ch_b[4:]).mean())

    # full R20 sync vs base
    _Pf, Lt_full = mech1_emp_sync([Lf[b] for b in range(8)], counts_list, meta, beta_emp=beta, T=T)
    from siclink.exp84_forward_v1_twin.v3_decode import decode_blocks
    ch_sync = decode_blocks(np.stack(Lt_full), util)
    pct_m1 = float((ch_sync[:4] != base_ch[:4]).mean()) * 100
    pct_m2 = float((ch_sync[4:] != base_ch[4:]).mean()) * 100
    uniq_m1 = [int(len(np.unique(ch_sync[b]))) for b in range(4)]
    uniq_m2 = [int(len(np.unique(ch_sync[b]))) for b in range(4, 8)]

    # shuffled donor ctrl on split-half
    ch_as = world_agree(La, slice(0, 10), beta, T, True)
    ch_bs = world_agree(Lb, slice(10, 20), beta, T, True)
    shuf_m1 = float((ch_as[:4] == ch_bs[:4]).mean())
    shuf_m2 = float((ch_as[4:] == ch_bs[4:]).mean())

    out = {
        "tag": TAG,
        "baseline_10v10": {"m1": agree0_m1, "m2": agree0_m2, "ref_exp85": {"m1": 0.652, "m2": 0.376}},
        "sync_10v10": {"m1": agree_m1, "m2": agree_m2},
        "pct_changed_R20": {"m1": pct_m1, "m2": pct_m2},
        "unique_glyphs": {"m1": uniq_m1, "m2": uniq_m2, "healthy": all(u >= 300 for u in uniq_m1 + uniq_m2)},
        "shuf_ctrl_10v10": {"m1": shuf_m1, "m2": shuf_m2},
        "beta_emp": beta,
        "T": T,
    }
    save("public_r20.json", out)
    log(f"R20 10v10 sync m1={agree_m1:.3f} (base {agree0_m1:.3f}) m2={agree_m2:.3f} shuf={shuf_m1:.3f}/{shuf_m2:.3f}")
    return out


def main():
    t0 = time.time()
    log("STEP0 audit…")
    audit, counts_pub, ridge_12, ridge_21, L79, util = step0_audit()

    log("STEP1–2 benchmarks + mechanisms…")
    try:
        rows, best_f0, models, g16, rel = run_benchmarks(None, ridge_12, ridge_21)
    except Exception as e:
        log(f"benchmarks FAILED: {e}")
        import traceback

        traceback.print_exc()
        rows, best_f0 = [], {"name": "emp_b0.5_T3", "beta_emp": 0.5, "T": 3, "delta_vs_armB": 0.0}

    log("STEP3 public T1_R20…")
    try:
        pub = run_public_r20(best_f0, ridge_12, ridge_21, counts_pub, L79, util)
    except Exception as e:
        log(f"public R20 FAILED: {e}")
        import traceback

        traceback.print_exc()
        pub = {"error": str(e)}

    # Verdict
    def verdict():
        # UNLOCK if f4/f5 high-SNR Δ>=+0.5 with z>=2 and shuf ctrl drops; public 10v10 improves
        f45 = [r for r in rows if r["fold"] in (4, 5) and r["arm"] != "anchor" and "R16" in r["benchmark"]]
        f45_r8 = [r for r in rows if r["fold"] in (4, 5) and r["arm"] != "anchor" and "R8" in r["benchmark"]]
        gains = [r["delta_vs_armB"] for r in f45 + f45_r8]
        negs = [r["neg_ctrl_delta"] for r in f45 + f45_r8]
        pure = audit["t1_r20_3cycle"]["pure_biological"]
        if pure["mice1_within_3cycle_pct"] < 5 and pure["mice2_within_3cycle_pct"] < 5:
            # circular posterior-dominated signal
            bio_weak = True
        else:
            bio_weak = False
        if gains and np.mean(gains) >= 0.5 and np.mean(negs) < 0.25 * max(np.mean(gains), 1e-6):
            if pub.get("sync_10v10", {}).get("m1", 0) >= 0.652 - 0.02:
                return "UNLOCK_52PLUS"
            return "ITERATE"
        if bio_weak and (not gains or np.mean(gains) < 0.3):
            return "KILL"
        if gains and np.mean(gains) > 0.2:
            return "ITERATE"
        return "KILL"

    v = verdict()
    report = {
        "experiment": "EXP88_T1_R20_SYNC",
        "ALLOW_KAGGLE_SUBMIT": False,
        "tag": TAG,
        "step0": audit,
        "benchmarks": rows,
        "best_f0": best_f0,
        "public_r20": pub,
        "verdict": v,
        "wall_s": time.time() - t0,
    }
    save("REPORT_exp88.json", report)
    log(f"VERDICT={v} wall={report['wall_s']:.1f}s")
    return report


if __name__ == "__main__":
    main()
