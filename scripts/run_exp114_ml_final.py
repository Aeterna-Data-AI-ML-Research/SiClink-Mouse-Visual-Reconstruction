#!/usr/bin/env python3
"""EXP114_ML_FINAL — Dual-likelihood twin (Gaussian 9*U + Poisson 6*U) on Mac MPS, Fold-0.

Unattended runner.  Local Mac MPS/CPU only.
  * ALLOW_KAGGLE_SUBMIT=False (asserted)
  * ZERO KRR blending into EXP114 predictions; ZERO tau grid (tau=0.20 T3, 0.17 T2)
  * Atomic checkpoints in .cache_tmp/exp114_dual_twin/ : step0.json, stage_a.json, seed_114..118.npz
  * No try/except around scoring: every failure crashes loudly (no proxy scores).

Y9 cache keys (EXP112 save format): {m}_s{0..3}, {m}_sqrt_w, {m}_r_tr, {m}_U, {m}_D
(there is NO {m}_mu / {m}_sd key in the cache; mu/sd are re-derived per training split here).
"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.linalg import solve

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import signed_templates
from scripts.exp35_residual_metric import view as exp35_view
from scripts.exp50_temporal_filters import score_time, time_bank, time_components
from scripts.exp73_t2 import prior as exp73_prior
from scripts.exp73_t2 import transfer as exp73_transfer
from scripts.run_exp29_gain39_timing import gain_ll as gain_ll_exp29
from siclink.exp28_krr_assign.features import WINDOWS, reliability
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp109_e2e_v1_twin.features import build_X_img, sta_masks_12
from siclink.exp110_sigmainv_twin.whiten import build_sigma_whiten
from siclink.exp111_fold0_standalone.ll import (
    build_A_session,
    build_A_unlabeled,
    exact_quad_ll,
    global_norm,
    unit_test_quad_ll,
    within_cov,
)
from siclink.exp112_aligned9u_twin.features import build_bank_Y9
from siclink.exp114_dual_twin.model import JointDualTwin
from siclink.exp114_dual_twin.poisson import (
    add_evidence,
    gain_ll_numpy,
    poisson_kl_deviance,
    profiled_gain_poisson_ll,
)
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

VERSION = "exp114_ml_v1"
OUT = ROOT / "runs/exp114_dual_twin"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp114_dual_twin"
CACHE.mkdir(parents=True, exist_ok=True)
REPORT_PATH = OUT / "REPORT_exp114_ml.json"
FRESH = os.environ.get("EXP114_FRESH", "0") == "1"

MICE = ("mice1", "mice2")
N_WIN = len(WINDOWS)  # 6
T9 = 9
TR_SESSIONS = [0, 1, 2]
TR_REPS = [0, 1, 2]
SESS_A = [0, 2]  # Stage A fit sessions (s1, s3)
REPS_A = [0, 1]  # Stage A fit reps
HOLD_T2_A = 1  # Stage A held-out session (s2)
INNER_T3_REP = 2  # Stage A held-out rep for inner T3 (R=1)

TAU_T3 = 0.20  # untouched — NO grid
TAU_T2 = 0.17  # untouched — NO grid
WQ_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, float("inf"))
SEEDS = (114, 115, 116, 117, 118)
STAGE_A_SEED = 114
MAX_EPOCHS = 100
BATCH = 128
LR = 2.5e-3
WD = 3e-2
MONITOR_EVERY = 10
MIN_PARAMS = 300_000

EXP112_PNG = {"T3": 19.96, "T2": 33.33}
EXP70_T3 = 22.520
EXP70_T2_1 = 38.982
EXP70_SESS = {
    "mice1": {0: 23.78, 1: 27.15, 2: 22.21},
    "mice2": {0: 20.72, 1: 20.19, 2: 21.07},
}
# EXP112 Step0 Base_KRR_9U_rel @ τ≈0.16: 24.53 / 36.62; EXP112B quote ≈24.73 / 36.81
PARITY = {"T3": 24.73, "T2": 36.81, "tol": 0.30}

CTX = SimpleNamespace()  # filled by load_all()


# ───────────────────────────── generic helpers ─────────────────────────────
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e114] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {
            str(k): clean(v)
            for k, v in o.items()
            if k not in ("L", "Ln", "pred", "preds", "state", "P")
        }
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        if np.isnan(v):
            return None
        if np.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (list, tuple)):
        return [clean(x) for x in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, Path):
        return str(o)
    return o


def atomic_json(path: Path, obj) -> None:
    path = Path(path)
    tmp = path.parent / (path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(clean(obj), f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays) -> None:
    path = Path(path)
    tmp = path.parent / (path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def wq_to_json(wq):
    return "inf" if (wq is None or np.isinf(wq)) else float(wq)


def wq_from_json(x):
    return float("inf") if x == "inf" else float(x)


def topk(L, yloc=None):
    if yloc is None:
        yloc = np.arange(L.shape[0])
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
        "R100_pct": float((order[:, :100] == yloc[:, None]).any(1).mean() * 100),
    }


def r20_fast(L) -> float:
    """R@20 with truth on the diagonal (square L); rank-based, no argsort."""
    d = np.diag(L)
    rank = (L > d[:, None]).sum(1)
    return float((rank < 20).mean() * 100)


def hybrid(L_norm, ids, util, S, tau):
    P = posterior(np.asarray(L_norm, np.float32), float(tau))
    pred_loc = (P @ util.T).argmax(1)
    pred_ids = ids[pred_loc]
    return float(S[pred_ids, ids].mean()), pred_ids, pred_loc


def score_L(L: np.ndarray, tau: float) -> dict:
    """global_norm → topk → posterior(τ fixed) @ utility → hybrid_S (S matrix)."""
    assert np.isfinite(L).all(), "non-finite log-likelihood matrix"
    Ln, scale = global_norm(L)
    tk = topk(Ln)
    h, pred, ploc = hybrid(Ln, CTX.ids, CTX.util, CTX.S, tau)
    return dict(
        **tk,
        Top1_post_pct=float((ploc == np.arange(len(ploc))).mean() * 100),
        hybrid_S=h,
        unique_preds=int(len(np.unique(pred))),
        scale=scale,
        tau=tau,
        pred=pred,
    )


def score_pack(Q, T, A, ids, util, S, tau):
    """EXP112 score_pack (exact_quad_ll path)."""
    L = exact_quad_ll(Q, T, A)
    Ln, scale = global_norm(L)
    tk = topk(Ln)
    h, pred, ploc = hybrid(Ln, ids, util, S, tau)
    post_t1 = float((ploc == np.arange(len(ploc))).mean() * 100)
    return dict(
        **tk,
        Top1_post_pct=post_t1,
        hybrid_S=h,
        unique_preds=int(len(np.unique(pred))),
        med_row_std=float(np.median(L.std(1))),
        scale=scale,
        tau=tau,
        pred=pred,
    )


def flat_UT(Y_UT):
    return Y_UT.reshape(*Y_UT.shape[:-2], -1)


def wflat(Y_GRUT, sw):
    return flat_UT(Y_GRUT) * sw.reshape(1, 1, -1)


def extract_regs_6u(raw_days):
    out = []
    for raw in raw_days:
        p = raw.reshape(-1, *raw.shape[-2:]).mean(0)
        reg, _ = time_bank(raw, p)
        G, R, U = raw.shape[:3]
        out.append(reg.reshape(G, R, U, N_WIN).astype(np.float32))
    return out


def krr_templates(Y_emp, ker):
    return signed_templates(Y_emp, ker)[0].astype(np.float64)


def inv_reg_unlabeled(c: np.ndarray) -> np.ndarray:
    """Same regularisation + inverse as build_A_unlabeled, but from a given covariance."""
    c = 0.55 * c + 0.45 * np.diag(c.diagonal()) + max(0.025, 0.2 * float(np.median(np.diag(c)))) * np.eye(len(c))
    return solve(c, np.eye(len(c)), assume_a="pos")


def seed_memo(pix: np.ndarray) -> ExactPairOCFMemo:
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo_exp114.npz")
    n0 = len(memo)
    for src in (
        ROOT / ".cache_tmp/exp112_aligned9u_twin/exact_pair_ocf_memo_exp112.npz",
        ROOT / "runs/exp50_reliable_time/pairs.npz",
        ROOT / "runs/exp73_evidence_ladder/t2_pairs0.npz",
        ROOT / ".cache_tmp/exact_pair_ocf_memo.npz",
    ):
        if src.exists():
            added = memo.seed_from_neighbors(src, n_glyphs=len(pix))
            log(f"memo seed {src.name}: +{added} (size={len(memo)})")
    for d in range(len(pix)):
        memo.set(d, d, 100.0)
    memo.save()
    log(f"memo_seed_size {n0}→{len(memo)}")
    return memo


def exact_png_mean(pred_ids, gt_ids, n_workers=4):
    sc = np.asarray(eval_ocf_closed_bank(pred_ids, gt_ids, CTX.pix, CTX.memo, n_workers=n_workers), np.float64)
    return float(sc.mean()), sc


def mean_mice(rows: dict, key: str) -> float:
    return float(np.mean([rows[m][key] for m in MICE]))


# ───────────────────────────── Poisson-side assets ─────────────────────────────
def pois_weights(m: str, sessions, reps) -> np.ndarray:
    """w = reliability^0.75 (mean-1 normalised) from FIT sessions×reps only."""
    R6 = CTX.regs6[m]
    means = np.mean([flat_UT(R6[s][:, reps].mean(1)) for s in sessions], 0)
    first = np.mean([flat_UT(R6[s][:, reps[0]]) for s in sessions], 0)
    w = reliability(means, first, CTX.ker, power=0.75)
    assert np.isfinite(w).all(), "non-finite pois weights"
    return w.astype(np.float64)


def pois_krr_rates(m: str, sessions, reps) -> np.ndarray:
    """Base_KRR 6U rate templates: empirical fit mean (G,U*6) → KRR (γ=1.0 → pure signed_templates)."""
    R6 = CTX.regs6[m]
    emp = np.mean([flat_UT(R6[s][:, reps].mean(1)) for s in sessions], 0).astype(np.float64)
    return np.maximum(krr_templates(emp, CTX.ker), 0.01)


def build_assets(m, fit_sessions, fit_reps, q_rep, t2_sess, with_transfer=False) -> SimpleNamespace:
    """Per-mouse query/Σ/gain assets for T3 (R=1, rep q_rep of each fit session) and T2 (unlabeled session)."""
    b = CTX.banks9[m]
    sw = b["sqrt_w"]
    Y9 = b["Y9_sess"]
    R6 = CTX.regs6[m]
    G = len(CTX.ids)
    covs = [within_cov(wflat(Y9[s][:, fit_reps], sw).reshape(G, len(fit_reps), -1)) for s in fit_sessions]
    mean_cov = np.mean(covs, 0)
    a = SimpleNamespace(m=m, sessions=list(fit_sessions))
    a.A3 = [build_A_session(covs[i], mean_cov) for i in range(len(fit_sessions))]
    a.Qq3 = [flat_UT(Y9[s][:, q_rep]) * sw for s in fit_sessions]
    a.Qp3 = [flat_UT(R6[s][:, q_rep]).astype(np.float64) for s in fit_sessions]
    gains = [flat_UT(R6[s][:, fit_reps].mean(1)).mean(0).astype(np.float64) for s in fit_sessions]
    a.gain = gains
    a.pool = np.mean(gains, 0)
    a.w6 = pois_weights(m, fit_sessions, fit_reps)
    # T2 (unlabeled held-out session, 4 repeats summed / averaged)
    assert Y9[t2_sess].shape[1] == 4 and R6[t2_sess].shape[1] == 4
    a.n2 = 4
    a.Qq2 = flat_UT(Y9[t2_sess].mean(1)) * sw
    a.A2 = build_A_unlabeled(wflat(Y9[t2_sess], sw).reshape(G, 4, -1))
    a.Qp2 = flat_UT(R6[t2_sess].sum(1)).astype(np.float64)
    # Σ_day_drift: between-day covariance of fit-session glyph means (ZERO held-out labels)
    Ms = np.stack([flat_UT(Y9[s][:, fit_reps].mean(1)) * sw for s in fit_sessions])  # S,G,D
    dev = (Ms - Ms.mean(0, keepdims=True)).reshape(-1, Ms.shape[-1])
    cov_drift = (dev.T @ dev) / (G * (len(fit_sessions) - 1))
    sig_w = within_cov(wflat(Y9[t2_sess], sw).reshape(G, 4, -1))
    a.A2_drift = inv_reg_unlabeled(cov_drift + 0.25 * sig_w)
    a.Qp2_tr = None
    if with_transfer:
        fit6 = [R6[s][:, fit_reps].reshape(G, len(fit_reps), -1).astype(np.float64) for s in fit_sessions]
        q = R6[t2_sess].reshape(G, 4, -1).astype(np.float64)
        corrected = exp73_transfer(exp73_prior(fit6), q)[:, [2, 3, 0, 1]]  # realign to original rep order
        qt = 0.75 * q + 0.25 * corrected
        assert qt.shape == q.shape and np.isfinite(qt).all()
        a.Qp2_tr = qt.sum(1)
    return a


def combine(arm: str, Lp, Lq, wq):
    if arm == "pois":
        return Lp
    if arm == "quad":
        return Lq
    assert arm == "dual", arm
    if wq is None or np.isinf(wq):
        return add_evidence(Lp, Lq, None)
    return add_evidence(Lp, Lq, float(wq))


class Scorer:
    """Lazily builds & caches log-lik matrices for a template set (Tq: (G,D9), Tp: (G,D6) per mouse)."""

    def __init__(self, AS: dict, Tq: dict, Tp: dict):
        self.AS, self.Tq, self.Tp = AS, Tq, Tp
        self.c = {}

    def clear(self):
        self.c = {}

    def _get(self, key, fn):
        if key not in self.c:
            self.c[key] = fn()
        return self.c[key]

    def Lp3(self, m, si):
        a = self.AS[m]

        def f():
            r = np.maximum(self.Tp[m], 0.01) * np.clip((a.gain[si] + 1e-3) / (a.pool + 1e-3), 0.25, 4.0)[None]
            return gain_ll_numpy(a.Qp3[si], r, a.w6)

        return self._get(("p3", m, si), f)

    def Lq3(self, m, si):
        a = self.AS[m]
        return self._get(("q3", m, si), lambda: exact_quad_ll(a.Qq3[si], self.Tq[m], a.A3[si]))

    def Lp2(self, m, transfer=False):
        a = self.AS[m]

        def f():
            Q = a.Qp2_tr if transfer else a.Qp2
            assert Q is not None
            r = np.maximum(self.Tp[m], 0.01)
            scale = np.clip((Q.mean(0) / a.n2 + 1e-3) / (r.mean(0) + 1e-3), 0.25, 4.0)
            return gain_ll_numpy(Q, r * scale[None], a.w6)

        return self._get(("p2", m, transfer), f)

    def Lq2(self, m, drift=False):
        a = self.AS[m]
        A = a.A2_drift if drift else a.A2
        return self._get(("q2", m, drift), lambda: exact_quad_ll(a.Qq2, self.Tq[m], A))


def agg3(packs: list, keep_pred: bool) -> dict:
    agg = {
        k: float(np.mean([p[k] for p in packs]))
        for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S")
    }
    agg["Top1_pct_sess"] = [p["Top1_pct"] for p in packs]
    agg["hybrid_S_sess"] = [p["hybrid_S"] for p in packs]
    agg["unique_sess"] = [p["unique_preds"] for p in packs]
    agg["mean_per_session_unique"] = float(np.mean(agg["unique_sess"]))
    agg["unique_preds"] = agg["mean_per_session_unique"]
    if keep_pred:
        agg["preds"] = [p["pred"] for p in packs]
    return agg


def eval_T3(sc: Scorer, arm: str, wq=None, tau=TAU_T3, keep_pred=False) -> dict:
    G = len(CTX.ids)
    out = {}
    for m in MICE:
        packs = []
        for si in range(len(sc.AS[m].sessions)):
            Lp = sc.Lp3(m, si) if arm != "quad" else None
            Lq = sc.Lq3(m, si) if arm != "pois" else None
            L = combine(arm, Lp, Lq, wq)
            assert L.shape == (G, G), L.shape  # True R=1: separate single-trial matrix, never averaged
            packs.append(score_L(L, tau))
        out[m] = agg3(packs, keep_pred)
    return out


def eval_T2(sc: Scorer, arm: str, wq=None, variant="plain", tau=TAU_T2, keep_pred=False) -> dict:
    out = {}
    for m in MICE:
        Lp = sc.Lp2(m, transfer=(variant == "transfer")) if arm != "quad" else None
        Lq = sc.Lq2(m, drift=(variant == "drift")) if arm != "pois" else None
        pack = score_L(combine(arm, Lp, Lq, wq), tau)
        agg = {k: pack[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique_preds")}
        agg["mean_per_session_unique"] = float(pack["unique_preds"])
        if keep_pred:
            agg["pred"] = pack["pred"]
        out[m] = agg
    return out


def fullref_T2() -> dict:
    """Base_KRR_exp74_FullRef (T2 only): exp73-style view + 0.75*score_time on 6U regs (real exp35/exp50 code)."""
    out = {}
    for m in MICE:
        raw = CTX.raw[m]
        train = [raw[s][:, :3] for s in TR_SESSIONS]
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
        fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
        q, y = time_bank(raw[3], np.mean(profiles, 0))
        temp = score_time(days, time_components(days, "t2"), y, CTX.ker, None)
        l_view = exp35_view(fit, q, CTX.ker, None)[2]
        L = add_evidence(l_view, temp, 0.75)
        pack = score_L(L, TAU_T2)
        out[m] = {k: pack[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique_preds")}
        log(f"FullRef T2 {m}: hS={pack['hybrid_S']:.2f} preT1={pack['Top1_pct']:.1f}")
    return out


# ───────────────────────────── data loading ─────────────────────────────
def load_all(device) -> None:
    patch_validation_folds()
    ids = load_fold_ids(0).seen.astype(np.int64)
    assert len(ids) == 2408
    CTX.ids = ids
    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    CTX.crisp = ((img[ids] >= 128) * 1.0).astype(np.float32)
    CTX.pix = ((img >= 128) * 255).astype(np.uint8)

    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    CTX.raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}
    kz = np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)
    CTX.ker = {k: kz[k] for k in ("K_tt", "K_ct", "K_inv", "HA", "HB")}
    CTX.ker["lam"] = float(kz["lam"])
    CTX.util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    CTX.S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]

    x_cache = ROOT / ".cache_tmp/exp109_e2e_v1_twin/X_img_f0.npz"
    if x_cache.exists():
        CTX.X = np.load(x_cache)["X"]
    else:
        CTX.X = build_X_img(CTX.crisp, np.arange(2408))
        np.savez_compressed(x_cache, X=CTX.X)
    assert CTX.X.shape[0] == 2408

    log("Building 6U latency-aligned count regs…")
    CTX.regs6 = {m: extract_regs_6u(CTX.raw[m]) for m in MICE}

    y9_cache = ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz"
    CTX.banks9 = {}
    if y9_cache.exists():
        z = np.load(y9_cache, allow_pickle=True)
        for m in MICE:
            CTX.banks9[m] = dict(
                Y9_sess=[z[f"{m}_s{s}"] for s in range(4)],
                sqrt_w=z[f"{m}_sqrt_w"].astype(np.float64),
                r_tr=z[f"{m}_r_tr"],
                U=int(z[f"{m}_U"]),
                D=int(z[f"{m}_D"]),
            )
        log(f"loaded EXP112 Y9 cache D={ {m: CTX.banks9[m]['D'] for m in MICE} }")
    else:
        for m in MICE:
            CTX.banks9[m] = build_bank_Y9(CTX.raw[m], fit_sessions=TR_SESSIONS, fit_reps=TR_REPS)
        log("built Y9 banks (cache missing)")
    CTX.U = {m: CTX.banks9[m]["U"] for m in MICE}
    CTX.D9 = {m: CTX.banks9[m]["D"] for m in MICE}
    CTX.D6 = {m: CTX.U[m] * N_WIN for m in MICE}
    assert CTX.D9["mice1"] == 134 * 9 and CTX.D9["mice2"] == 78 * 9
    for m in MICE:
        assert CTX.regs6[m][0].shape == (2408, 4, CTX.U[m], N_WIN), CTX.regs6[m][0].shape


# ───────────────────────────── training ─────────────────────────────
def build_targets(sessions, reps) -> dict:
    """Training targets for one fit split (sessions × reps).  Trial order = sessions-major, reps-minor,
    identical for Y9 and C6 so the same (session,rep) draw index feeds both heads."""
    tg = {}
    G = len(CTX.ids)
    for m in MICE:
        b = CTX.banks9[m]
        U = b["U"]
        sw = b["sqrt_w"]
        stack = np.concatenate([b["Y9_sess"][s][:, reps] for s in sessions], 1)  # G,n,U,9
        n = stack.shape[1]
        Ym = (stack.mean(1) * sw.reshape(U, T9)).astype(np.float32)  # weighted mean target (G,U,9)
        Ytr = (flat_UT(stack) * sw.reshape(1, 1, -1)).astype(np.float32)  # G,n,D9
        assert np.allclose(Ytr.mean(1), flat_UT(Ym), atol=1e-4)
        mu = Ym.mean(0)
        sd = np.maximum(Ym.std(0), 1e-3)
        Ymn = ((Ym - mu) / sd).astype(np.float32)
        Ytn = ((Ytr - mu.reshape(-1)) / sd.reshape(-1)).astype(np.float32)
        W = build_sigma_whiten(Ytn)[1]
        c6 = np.concatenate([CTX.regs6[m][s][:, reps] for s in sessions], 1).astype(np.float32)  # G,n,U,6
        assert c6.shape == (G, n, U, N_WIN) and c6.min() >= 0.0
        mrate = c6.mean((0, 1))
        w_p = pois_weights(m, sessions, reps).reshape(U, N_WIN)
        tg[m] = SimpleNamespace(
            U=U, n=n, Ym_raw=Ym, y9m=Ymn, y9tr=Ytn, mu=mu, sd=sd, W=W.astype(np.float32),
            c6tr=c6, c6m=c6.mean(1).astype(np.float32), w_p=w_p.astype(np.float32),
            mrate=mrate.astype(np.float32),
        )
    return tg


@torch.no_grad()
def predict_all(model, X, tg, device) -> dict:
    model.eval()
    Xt = torch.from_numpy(X).to(device)
    o = {m: ([], []) for m in MICE}
    for i0 in range(0, len(X), 128):
        (mu1, r1), (mu2, r2) = model(Xt[i0 : i0 + 128])
        o["mice1"][0].append(mu1.cpu().numpy())
        o["mice1"][1].append(r1.cpu().numpy())
        o["mice2"][0].append(mu2.cpu().numpy())
        o["mice2"][1].append(r2.cpu().numpy())
    out = {}
    for m in MICE:
        mu = np.concatenate(o[m][0]) * tg[m].sd + tg[m].mu  # denormalised (weighted-Y9 space)
        r = np.concatenate(o[m][1])  # raw physical rates (never whitened / z-scored)
        out[m] = (mu.astype(np.float32), r.astype(np.float32))
    return out


def head_loss(mu, r, T, ixt, t, log_s, log_sp, readout):
    """loss_m = L_gauss + L_pois + reg_M, with 4 weighted terms returned for logging."""
    B = mu.shape[0]
    D9 = mu.shape[1] * mu.shape[2]
    mu_f = mu.reshape(B, D9)
    ym = T["y9m"][ixt].reshape(B, D9)
    yr = T["y9tr"][ixt, t]
    W = T["W"]
    mu_w, ym_w, yr_w = mu_f @ W, ym @ W, yr @ W
    L_wmse = ((mu_w - ym_w) ** 2).mean()
    L_mat = yr_w @ mu_w.T - 0.5 * (mu_w**2).sum(1, keepdim=True).T
    sc = log_s.exp().clamp(0.02, 2.0)
    arange = torch.arange(B, device=mu.device)
    L_gence = F.cross_entropy(L_mat * sc, arange)
    # Poisson head (physical rates — no whitening)
    c_mean = T["c6m"][ixt]  # B,U,6
    c_r1 = T["c6tr"][ixt, t].reshape(B, -1)  # B,D6 raw single-trial counts
    dev = poisson_kl_deviance(r, c_mean)
    L_dev = (T["w_norm"] * dev / T["den"]).mean()
    Lp = profiled_gain_poisson_ll(c_r1, r.reshape(B, -1), T["w_flat"])
    scp = log_sp.exp().clamp(1e-4, 2.0)
    L_pce = F.cross_entropy(Lp * scp, arange)
    reg = readout.reg_M()
    terms = [L_wmse, 0.05 * L_gence, 1.0 * L_dev, 0.05 * L_pce, reg]
    loss = terms[0] + terms[1] + terms[2] + terms[3] + terms[4]
    return loss, torch.stack([x.detach() for x in terms])


def train_dual(tg, X, device, seed, epochs, t_max, monitor_fn=None, monitor_every=MONITOR_EVERY, snap_eps=(), tag=""):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    G = len(X)
    U1, U2 = tg["mice1"].U, tg["mice2"].U
    model = JointDualTwin(U1, U2)
    model.init_sta(
        sta_masks_12(X, tg["mice1"].Ym_raw, np.arange(G)),
        sta_masks_12(X, tg["mice2"].Ym_raw, np.arange(G)),
    )
    model.readout_m1.init_poisson_bias(tg["mice1"].mrate)  # b_p = inv_softplus(mean train rate)
    model.readout_m2.init_poisson_bias(tg["mice2"].mrate)
    model.to(device)

    Xt = torch.from_numpy(X).to(device)
    T = {}
    for m in MICE:
        g = tg[m]
        T[m] = dict(
            y9m=torch.from_numpy(g.y9m).to(device),
            y9tr=torch.from_numpy(g.y9tr).to(device),
            W=torch.from_numpy(g.W).to(device),
            c6m=torch.from_numpy(g.c6m).to(device),
            c6tr=torch.from_numpy(g.c6tr.reshape(G, g.n, -1)).to(device),
            w_norm=torch.from_numpy(g.w_p).to(device),
            w_flat=torch.from_numpy(g.w_p.reshape(-1)).to(device),
            den=torch.from_numpy(g.mrate + 0.1).to(device),
        )
    ro = {"mice1": model.readout_m1, "mice2": model.readout_m2}
    log_s = {m: nn.Parameter(torch.zeros((), device=device)) for m in MICE}
    log_sp = {m: nn.Parameter(torch.zeros((), device=device)) for m in MICE}

    with torch.no_grad():
        model.eval()
        ix = torch.arange(min(128, G), device=device)
        (mu1, r1), (mu2, r2) = model(Xt[ix])
        for m, mu, r in (("mice1", mu1, r1), ("mice2", mu2, r2)):
            B = len(ix)
            t = torch.randint(0, tg[m].n, (B,), device=device)
            muw = mu.reshape(B, -1) @ T[m]["W"]
            yrw = T[m]["y9tr"][ix, t] @ T[m]["W"]
            L_mat = yrw @ muw.T - 0.5 * (muw**2).sum(1, keepdim=True).T
            s = float(L_mat.float().std().clamp_min(1e-3).cpu())
            log_s[m].copy_(torch.tensor(np.log(1.5 / s), dtype=torch.float32, device=device))
            Lp = profiled_gain_poisson_ll(T[m]["c6tr"][ix, t], r.reshape(B, -1), T[m]["w_flat"])
            sp = float(Lp.float().std().clamp_min(1e-3).cpu())
            log_sp[m].copy_(torch.tensor(np.log(1.5 / sp), dtype=torch.float32, device=device))

    opt = torch.optim.AdamW(
        list(model.parameters()) + list(log_s.values()) + list(log_sp.values()), lr=LR, weight_decay=WD
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=t_max)

    best = {m: {"ep": None, "score": -1e9, "state": None} for m in MICE}
    curve, snaps, term_log = [], {}, {}
    names = ("wmse", "0.05*GenCE", "1.0*pois_dev", "0.05*PoisCE", "reg_M")
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(G)
        acc = {m: torch.zeros(5, device=device) for m in MICE}
        nb = 0
        for i0 in range(0, G, BATCH):
            ix = order[i0 : i0 + BATCH]
            if len(ix) < 8:
                continue
            ixt = torch.from_numpy(ix).to(device)
            xb = Xt[ixt] + torch.randn_like(Xt[ixt]) * 0.05
            (mu1, r1), (mu2, r2) = model(xb)
            B = len(ix)
            loss_tot = 0.0
            for m, mu, r in (("mice1", mu1, r1), ("mice2", mu2, r2)):
                t = torch.randint(0, tg[m].n, (B,), device=device)  # shared (session,rep) draw for both heads
                lm, tm = head_loss(mu, r, T[m], ixt, t, log_s[m], log_sp[m], ro[m])
                loss_tot = loss_tot + lm
                acc[m] += tm
            opt.zero_grad()
            loss_tot.backward()
            opt.step()
            nb += 1
        sched.step()
        tl = {m: (acc[m] / max(nb, 1)).cpu().numpy() for m in MICE}
        assert all(np.isfinite(tl[m]).all() for m in MICE), f"non-finite loss terms ep{ep}: {tl}"
        if ep == 1 or ep == epochs:
            key = "epoch1" if ep == 1 else "final"
            term_log[key] = {m: dict(zip(names, map(float, tl[m]))) for m in MICE}
            for m in MICE:
                log(f"{tag} ep{ep} {m} " + " ".join(f"{n}={v:.4f}" for n, v in term_log[key][m].items()))
        elif ep % 10 == 0:
            log(f"{tag} ep{ep}/{epochs} " + " | ".join(f"{m}:{float(tl[m][:4].sum()):.4f}" for m in MICE))
        if ep in snap_eps:
            snaps[ep] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if monitor_fn is not None and (ep % monitor_every == 0 or ep == epochs):
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            metrics = monitor_fn(model)
            curve.append(dict(ep=ep, **metrics))
            for m in MICE:
                k = "m1" if m == "mice1" else "m2"
                sc = 0.5 * metrics[f"T3_R20_dual_{k}"] + 0.5 * metrics[f"T2_R20_dual_{k}"]
                log(
                    f"  [{tag}] ep{ep} {m} R20 T3 pois/quad/dual="
                    f"{metrics[f'T3_R20_pois_{k}']:.1f}/{metrics[f'T3_R20_quad_{k}']:.1f}/{metrics[f'T3_R20_dual_{k}']:.1f} "
                    f"T2 pois/quad/dual={metrics[f'T2_R20_pois_{k}']:.1f}/{metrics[f'T2_R20_quad_{k}']:.1f}/{metrics[f'T2_R20_dual_{k}']:.1f} "
                    f"sel={sc:.2f}"
                )
                if sc > best[m]["score"]:
                    best[m] = dict(ep=ep, score=sc, state=copy.deepcopy(state))
    return dict(model=model, best=best, curve=curve, snaps=snaps, term_log=term_log)


# ───────────────────────────── main ─────────────────────────────
def fmt_row(rows):
    m1, m2 = rows["mice1"], rows["mice2"]
    return (
        f"{0.5*(m1['Top1_pct']+m2['Top1_pct']):4.1f}/{0.5*(m1['Top1_post_pct']+m2['Top1_post_pct']):4.1f}/"
        f"{0.5*(m1['R100_pct']+m2['R100_pct']):5.1f}/{0.5*(m1['hybrid_S']+m2['hybrid_S']):5.2f}"
    )


def main():
    t_all = time.time()
    report = dict(
        experiment="EXP114_ML_FINAL",
        version=VERSION,
        ALLOW_KAGGLE_SUBMIT=False,
        constraints=dict(krr_blend_in_exp114=False, tau_grid=False, tau_T3=TAU_T3, tau_T2=TAU_T2),
        gates={},
    )

    def save_report():
        report["wall_so_far"] = time.time() - t_all
        atomic_json(REPORT_PATH, report)

    def gate(name, ok, detail=""):
        assert bool(ok), f"GATE FAIL [{name}]: {detail}"
        report["gates"][name] = dict(status="PASS", detail=str(detail))
        log(f"GATE PASS [{name}] {detail}")

    # ── Gates 1,2: mandatory code print ──
    print("=== PRE-RUN CODE PRINT ===", flush=True)
    print_snip(ROOT / "scripts/run_exp29_gain39_timing.py", "def gain_ll", 5, "(1) gain_ll (verbatim)")
    print_snip(ROOT / "siclink/exp114_dual_twin/poisson.py", "def poisson_kl_deviance", 6, "(2a) poisson_kl_deviance")
    print_snip(ROOT / "siclink/exp114_dual_twin/model.py", "def forward(self, F_core", 12, "(2b) DualLikelihoodReadout.forward")
    report["gates"]["code_print"] = dict(status="PASS", detail="gain_ll + poisson_kl_deviance + DualLikelihoodReadout.forward printed")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")
    print(f"device={device.type}", flush=True)
    report["device"] = device.type

    # ── Gate 3: gain_ll torch vs reference (row-centered) ──
    rng = np.random.default_rng(114)
    c_t = rng.poisson(2.0, (64, 48)).astype(np.float64)
    r_t = np.abs(rng.normal(1.0, 0.8, (80, 48)))
    r_t[:6, :4] = 0.0  # exercise the 0.01 rate floor
    w_t = rng.uniform(0.1, 2.0, 48)
    L_ref = gain_ll_exp29(c_t, r_t, w_t)
    L_np = gain_ll_numpy(c_t, r_t, w_t)
    L_th = profiled_gain_poisson_ll(torch.from_numpy(c_t), torch.from_numpy(r_t), torch.from_numpy(w_t)).numpy()
    e_th = float(np.max(np.abs((L_th - L_th.mean(1, keepdims=True)) - (L_ref - L_ref.mean(1, keepdims=True)))))
    e_np = float(np.max(np.abs(L_np - L_ref)))
    gate("3_gain_ll_torch_vs_ref", e_th < 1e-4 and e_np < 1e-6, f"max|row-centered L_torch-L_ref|={e_th:.2e} numpy={e_np:.2e}")

    # ── Gate 4: Poisson KL deviance non-negativity ──
    cd = torch.from_numpy(np.concatenate([rng.poisson(1.5, (200, 40)), np.zeros((20, 40))]).astype(np.float64))
    rd = torch.from_numpy(np.abs(rng.normal(1.0, 1.0, (220, 40))))
    rd[:10, :5] = 0.0
    dev = poisson_kl_deviance(rd, cd)
    dev_cc = poisson_kl_deviance(cd, cd)
    gate("4_deviance_nonneg", bool((dev >= -1e-6).all()) and float(dev_cc.abs().max()) < 1e-6,
         f"min dev={float(dev.min()):.2e} max dev(c,c)={float(dev_cc.abs().max()):.2e}")

    # ── Load everything ──
    load_all(device)
    ids, util, S = CTX.ids, CTX.util, CTX.S
    G = len(ids)

    # ── Gate 7: disjointness ──
    assert TR_SESSIONS == [0, 1, 2] and 3 not in TR_SESSIONS
    assert TR_REPS == [0, 1, 2] and 3 not in TR_REPS
    gate("7_disjoint", len(ids) == 2408 and 3 not in TR_SESSIONS and 3 not in TR_REPS,
         f"|ids|={len(ids)} tr_sessions={TR_SESSIONS} tr_reps={TR_REPS}")

    # ── Gate 5: C6_raw ≥ 0 ──
    mins = {m: float(min(r.min() for r in CTX.regs6[m])) for m in MICE}
    gate("5_C6_nonneg", all(v >= 0.0 for v in mins.values()), f"min C6 per mouse={mins}")

    # memo (warm)
    CTX.memo = seed_memo(CTX.pix)
    report["memo_seed_size"] = len(CTX.memo)

    # ── Gate 8a: zero BN + n_params, exact_quad_ll ──
    model0 = JointDualTwin(134, 78)
    has_bn = any(isinstance(mod, nn.modules.batchnorm._BatchNorm) for mod in model0.modules())
    n_params = model0.n_params()
    gate("8a_zero_BN_nparams", (not has_bn) and n_params >= MIN_PARAMS, f"BN={has_bn} n_params={n_params}")
    report["n_params"] = n_params
    del model0
    Qr = rng.normal(size=(64, 32))
    Tr_ = rng.normal(size=(64, 32))
    Ar = np.eye(32) + 0.1 * rng.normal(size=(32, 32))
    Ar = 0.5 * (Ar + Ar.T) + np.eye(32)
    qerr = unit_test_quad_ll(Qr, Tr_, np.linalg.inv(Ar))
    gate("8b_exact_quad_ll", qerr < 1e-5, f"max_err={qerr:.2e} atol=1e-5")

    # ── Base templates (Base_KRR) ──
    T9r, Tp_krr = {}, {}
    for m in MICE:
        stack = np.concatenate([CTX.banks9[m]["Y9_sess"][s][:, TR_REPS] for s in TR_SESSIONS], 1)
        T9r[m] = krr_templates(flat_UT(stack.mean(1)) * CTX.banks9[m]["sqrt_w"], CTX.ker)
        Tp_krr[m] = pois_krr_rates(m, TR_SESSIONS, TR_REPS)

    log("Building fit-only final assets (Σ / gains / reliability / transfer)…")
    AS_final = {m: build_assets(m, TR_SESSIONS, TR_REPS, q_rep=3, t2_sess=3, with_transfer=True) for m in MICE}

    # ── Gate 8c: row-permutation invariance on gain_ll AND add_evidence(L_pois, L_quad, w) ──
    m0 = "mice1"
    a0 = AS_final[m0]
    nq = 400
    perm = np.random.default_rng(1).permutation(nq)
    Qp, Qq = a0.Qp3[0][:nq], a0.Qq3[0][:nq]
    r0 = Tp_krr[m0]
    Lp0 = gain_ll_numpy(Qp, r0, a0.w6)
    Lp1 = gain_ll_numpy(Qp[perm], r0, a0.w6)
    Lq0 = exact_quad_ll(Qq, T9r[m0], a0.A3[0])
    Lq1 = exact_quad_ll(Qq[perm], T9r[m0], a0.A3[0])
    e_g = float(np.max(np.abs(Lp1 - Lp0[perm])))
    e_a = float(np.max(np.abs(add_evidence(Lp1, Lq1, 1.0) - add_evidence(Lp0, Lq0, 1.0)[perm])))
    perm_r = np.random.default_rng(2).permutation(len(c_t))
    e_r = float(np.max(np.abs(gain_ll_numpy(c_t[perm_r], r_t, w_t) - gain_ll_numpy(c_t, r_t, w_t)[perm_r])))
    gate("8c_row_perm_invariance", e_g < 1e-4 and e_a < 1e-4 and e_r < 1e-4,
         f"gain_ll={e_g:.2e} add_evidence={e_a:.2e} random={e_r:.2e} atol=1e-4")

    # ── Gate 6: Base_KRR_9U_rel parity vs EXP112B (+ Gate 9 True R=1) ──
    # Parity numbers (≈24.73 / 36.81) are EXP112/112B diagnostic hybrid_S at τ≈0.16.
    # Official EXP114 decode stays at untouched τ=0.20 / 0.17 (row1_* below).
    sc_base = Scorer(AS_final, T9r, Tp_krr)
    row1_T3 = eval_T3(sc_base, "quad", tau=TAU_T3)
    row1_T2 = eval_T2(sc_base, "quad", tau=TAU_T2)
    parity_T3 = eval_T3(sc_base, "quad", tau=0.16)
    parity_T2 = eval_T2(sc_base, "quad", tau=0.16)
    p3, p2 = mean_mice(parity_T3, "hybrid_S"), mean_mice(parity_T2, "hybrid_S")
    gate("6_parity_vs_EXP112B",
         abs(p3 - PARITY["T3"]) < PARITY["tol"] and abs(p2 - PARITY["T2"]) < PARITY["tol"],
         f"T3 hS@0.16={p3:.3f} (≈{PARITY['T3']}) T2 hS@0.16={p2:.3f} (≈{PARITY['T2']}) "
         f"tol={PARITY['tol']} | official τ T3={mean_mice(row1_T3,'hybrid_S'):.3f} T2={mean_mice(row1_T2,'hybrid_S'):.3f}")
    t1_all = {m: row1_T3[m]["Top1_pct_sess"] for m in MICE}
    gate("9_true_R1_top1_lt15",
         all(v < 15.0 for m in MICE for v in t1_all[m]),
         f"pre-Sinkhorn Top-1 per separate (2408,2408) matrix: {t1_all}")

    # ── Gate 10: T2 unlabeled rate-scaling sanity (Base KRR templates) ──
    med = {}
    for m in MICE:
        a = AS_final[m]
        r = np.maximum(Tp_krr[m], 0.01)
        gs = np.clip((a.Qp2.mean(0) / a.n2 + 1e-3) / (r.mean(0) + 1e-3), 0.25, 4.0)
        med[m] = float(np.median(gs))
    gate("10_T2_rate_scale_median", all(0.6 <= v <= 1.6 for v in med.values()), f"median(gain_scale_s4)={med}")
    save_report()

    # ═══════════════ STEP 0 — Base_KRR physics (6 rows) ═══════════════
    print("\n=== STEP0 Base_KRR physics (T3 s1..s3 rep3 τ=0.20 | T2 s4 τ=0.17) ===", flush=True)
    t0 = time.time()
    step0 = {"Task3_R1": {}, "Task2_s4": {}}
    step0["Task3_R1"]["1_Base_KRR_9U_quad_only"] = row1_T3
    step0["Task2_s4"]["1_Base_KRR_9U_quad_only"] = row1_T2
    step0["Task2_s4"]["2_Base_KRR_9U_quad_SigmaDrift"] = eval_T2(sc_base, "quad", variant="drift")
    step0["Task3_R1"]["3_Base_KRR_6U_pois_only"] = eval_T3(sc_base, "pois")
    step0["Task2_s4"]["3_Base_KRR_6U_pois_only"] = eval_T2(sc_base, "pois")
    step0["Task3_R1"]["4_Base_KRR_Dual"] = eval_T3(sc_base, "dual", 1.0)
    step0["Task2_s4"]["4_Base_KRR_Dual"] = eval_T2(sc_base, "dual", 1.0)
    step0["Task2_s4"]["5_Base_KRR_Dual+transfer"] = eval_T2(sc_base, "dual", 1.0, variant="transfer")
    step0["Task2_s4"]["6_Base_KRR_exp74_FullRef"] = fullref_T2()
    sc_base.clear()

    arms = sorted(set(step0["Task3_R1"]) | set(step0["Task2_s4"]))
    print(f"{'arm':34s} | {'T3 preT1/postT1/R100/hS':26s} | {'T2 preT1/postT1/R100/hS':26s}", flush=True)
    for arm in arms:
        t3 = fmt_row(step0["Task3_R1"][arm]) if arm in step0["Task3_R1"] else "(T3 n/a)"
        t2 = fmt_row(step0["Task2_s4"][arm]) if arm in step0["Task2_s4"] else "(T2 n/a)"
        print(f"{arm:34s} | {t3:26s} | {t2:26s}", flush=True)
    step0_wall = time.time() - t0
    atomic_json(CACHE / "step0.json", dict(version=VERSION, step0=step0, gates=report["gates"], wall=step0_wall))
    log(f"step0.json saved wall={step0_wall:.1f}s")
    report["step0"] = step0
    report["step0_wall"] = step0_wall
    save_report()

    # ═══════════════ STAGE A (seed 114; s1,s3 reps{0,1} → s2) ═══════════════
    print("\n=== STAGE A Inner Lock (s1,s3 reps{0,1} → hold s2; inner T3 = s1,s3 rep2) ===", flush=True)
    tA = time.time()
    stage_a_path = CACHE / "stage_a.json"
    stage_a = None
    if stage_a_path.exists() and not FRESH:
        stage_a = json.loads(stage_a_path.read_text())
        assert stage_a.get("version") == VERSION and stage_a.get("complete") is True, "stale stage_a.json"
        log(f"RESUME stage_a.json best_epoch={stage_a['best_epoch']} w_quad*={stage_a['w_quad_star']}")
    if stage_a is None:
        tgA = build_targets(SESS_A, REPS_A)
        AS_in = {m: build_assets(m, SESS_A, REPS_A, q_rep=INNER_T3_REP, t2_sess=HOLD_T2_A) for m in MICE}

        def monitor_A(model):
            P = predict_all(model, CTX.X, tgA, device)
            sc = Scorer(
                AS_in,
                {m: flat_UT(P[m][0]).astype(np.float64) for m in MICE},
                {m: flat_UT(P[m][1]).astype(np.float64) for m in MICE},
            )
            out = {}
            for m in MICE:
                k = "m1" if m == "mice1" else "m2"
                nsA = len(SESS_A)
                for kind in ("pois", "quad", "dual"):
                    r3 = [
                        r20_fast(
                            combine(
                                kind,
                                sc.Lp3(m, si) if kind != "quad" else None,
                                sc.Lq3(m, si) if kind != "pois" else None,
                                1.0,
                            )
                        )
                        for si in range(nsA)
                    ]
                    out[f"T3_R20_{kind}_{k}"] = float(np.mean(r3))
                    out[f"T2_R20_{kind}_{k}"] = r20_fast(
                        combine(
                            kind,
                            sc.Lp2(m) if kind != "quad" else None,
                            sc.Lq2(m) if kind != "pois" else None,
                            1.0,
                        )
                    )
            return out

        resA = train_dual(
            tgA, CTX.X, device, STAGE_A_SEED, epochs=MAX_EPOCHS, t_max=MAX_EPOCHS,
            monitor_fn=monitor_A, monitor_every=MONITOR_EVERY, tag="A",
        )
        assert all(resA["best"][m]["ep"] is not None for m in MICE)
        ep1, ep2 = resA["best"]["mice1"]["ep"], resA["best"]["mice2"]["ep"]
        log(f"Stage A best_epoch m1={ep1} m2={ep2}")
        # predictions from each mouse's OWN best snapshot (core + readout from the same epoch)
        PA = {}
        for m in MICE:
            resA["model"].load_state_dict(resA["best"][m]["state"])
            PA[m] = predict_all(resA["model"], CTX.X, tgA, device)[m]
        scA = Scorer(
            AS_in,
            {m: flat_UT(PA[m][0]).astype(np.float64) for m in MICE},
            {m: flat_UT(PA[m][1]).astype(np.float64) for m in MICE},
        )
        # lock w_quad* via inner hybrid_S (τ fixed 0.20 / 0.17)
        wq_table = {}
        for wq in WQ_GRID:
            t3h = eval_T3(scA, "dual", wq)
            t2h = eval_T2(scA, "dual", wq)
            row = dict(
                T3_hS=mean_mice(t3h, "hybrid_S"),
                T2_hS=mean_mice(t2h, "hybrid_S"),
                T3_hS_m=[t3h[m]["hybrid_S"] for m in MICE],
                T2_hS_m=[t2h[m]["hybrid_S"] for m in MICE],
            )
            row["score"] = 0.5 * row["T3_hS"] + 0.5 * row["T2_hS"]
            wq_table[str(wq_to_json(wq))] = row
            log(f"  w_quad={wq_to_json(wq)} inner T3 hS={row['T3_hS']:.2f} T2 hS={row['T2_hS']:.2f} score={row['score']:.2f}")
        wq_star = max(WQ_GRID, key=lambda w: wq_table[str(wq_to_json(w))]["score"])
        log(f"w_quad* = {wq_to_json(wq_star)}")
        inner_final = {
            "pois": dict(T3=mean_mice(eval_T3(scA, "pois"), "hybrid_S"), T2=mean_mice(eval_T2(scA, "pois"), "hybrid_S")),
            "quad": dict(T3=mean_mice(eval_T3(scA, "quad"), "hybrid_S"), T2=mean_mice(eval_T2(scA, "quad"), "hybrid_S")),
        }
        scA.clear()
        stage_a = dict(
            version=VERSION, complete=True, seed=STAGE_A_SEED,
            best_epoch=dict(m1=int(ep1), m2=int(ep2)),
            best_score=dict(m1=resA["best"]["mice1"]["score"], m2=resA["best"]["mice2"]["score"]),
            w_quad_star=wq_to_json(wq_star), w_quad_table=wq_table, inner_hybrid_pois_quad=inner_final,
            curve=resA["curve"], term_log=resA["term_log"],
            split="s1,s3 reps{0,1} → s2 (inner T3 = s1,s3 rep2)", wall=time.time() - tA,
            note="Y9 banks are the EXP112 cache (profile/filt/mu/sd/sqrt_w fit on s1..s3 reps0-2), same inner convention as EXP112.",
        )
        atomic_json(stage_a_path, stage_a)
        log(f"stage_a.json saved wall={time.time()-tA:.1f}s")
        del resA
    ep1, ep2 = int(stage_a["best_epoch"]["m1"]), int(stage_a["best_epoch"]["m2"])
    wq_star = wq_from_json(stage_a["w_quad_star"])
    report["stage_a"] = stage_a
    save_report()

    # ═══════════════ STAGE B (seeds 114..118, Fold-0 legal train) ═══════════════
    print("\n=== STAGE B Fold-0 Full-Bank Refit (seeds 114..118) ===", flush=True)
    tB = time.time()
    tgB = build_targets(TR_SESSIONS, TR_REPS)
    max_ep = max(ep1, ep2)
    log(f"Stage B max_ep={max_ep} (ep_m1={ep1}, ep_m2={ep2}) T_max={max_ep}")
    seed_term_logs = {}
    for seed in SEEDS:
        path = CACHE / f"seed_{seed}.npz"
        if path.exists() and not FRESH:
            z = np.load(path)
            assert int(z["ep1"]) == ep1 and int(z["ep2"]) == ep2 and int(z["seed"]) == seed, f"stale {path.name}"
            log(f"RESUME {path.name}")
            continue
        ts = time.time()
        res = train_dual(
            tgB, CTX.X, device, seed, epochs=max_ep, t_max=max_ep, snap_eps=tuple(sorted({ep1, ep2})), tag=f"B{seed}"
        )
        arrs = {}
        for m, ep in (("mice1", ep1), ("mice2", ep2)):
            res["model"].load_state_dict(res["snaps"][ep])
            mu, r = predict_all(res["model"], CTX.X, tgB, device)[m]
            k = "m1" if m == "mice1" else "m2"
            arrs[f"mu_9u_{k}"] = mu
            arrs[f"r_6u_{k}"] = r
        atomic_npz(path, seed=seed, ep1=ep1, ep2=ep2, **arrs)
        seed_term_logs[str(seed)] = res["term_log"]
        log(f"saved {path.name} wall={time.time()-ts:.1f}s")
        del res
    stage_b_wall = time.time() - tB
    log(f"Stage B wall={stage_b_wall:.1f}s")

    def load_seeds(seeds):
        mu = {m: [] for m in MICE}
        rr = {m: [] for m in MICE}
        for s in seeds:
            z = np.load(CACHE / f"seed_{s}.npz")
            for m in MICE:
                k = "m1" if m == "mice1" else "m2"
                mu[m].append(z[f"mu_9u_{k}"])
                rr[m].append(z[f"r_6u_{k}"])
        Tq = {m: flat_UT(np.mean(mu[m], 0)).astype(np.float64) for m in MICE}
        Tp = {m: flat_UT(np.mean(rr[m], 0)).astype(np.float64) for m in MICE}
        return Tq, Tp

    Tq5, Tp5 = load_seeds(SEEDS)
    Tq3, Tp3 = load_seeds(SEEDS[:3])
    for m in MICE:
        assert Tq5[m].shape == (G, CTX.D9[m]) and Tp5[m].shape == (G, CTX.D6[m])
        assert (Tp5[m] >= 0).all()
    report["stage_b"] = dict(seeds=list(SEEDS), max_epochs=max_ep, wall=stage_b_wall, term_logs=seed_term_logs)
    save_report()

    # ═══════════════ OFFICIAL FOLD-0 STANDALONE + REAL PNG ═══════════════
    print("\n=== Official Fold-0 Standalone (hybrid_S + REAL Exact PNG) ===", flush=True)
    tE = time.time()
    sc5 = Scorer(AS_final, Tq5, Tp5)
    sc3 = Scorer(AS_final, Tq3, Tp3)
    scB = Scorer(AS_final, T9r, Tp_krr)

    master = {"Task3_R1": {}, "Task2_s4": {}}
    master["Task3_R1"]["Base_KRR_Dual"] = eval_T3(scB, "dual", 1.0, keep_pred=True)
    master["Task2_s4"]["Base_KRR_Dual"] = eval_T2(scB, "dual", 1.0, keep_pred=True)
    master["Task3_R1"]["Base_KRR_Dual_wq*"] = eval_T3(scB, "dual", wq_star)
    master["Task2_s4"]["Base_KRR_Dual_wq*"] = eval_T2(scB, "dual", wq_star)
    master["Task3_R1"]["EXP114_Pois_Only"] = eval_T3(sc5, "pois")
    master["Task2_s4"]["EXP114_Pois_Only"] = eval_T2(sc5, "pois")
    master["Task3_R1"]["EXP114_Quad_Only"] = eval_T3(sc5, "quad")
    master["Task2_s4"]["EXP114_Quad_Only"] = eval_T2(sc5, "quad")
    master["Task3_R1"]["EXP114_Dual_STANDALONE"] = eval_T3(sc5, "dual", wq_star, keep_pred=True)
    master["Task2_s4"]["EXP114_Dual_STANDALONE"] = eval_T2(sc5, "dual", wq_star, keep_pred=True)
    master["Task3_R1"]["EXP114_Dual_3seed"] = eval_T3(sc3, "dual", wq_star)
    master["Task2_s4"]["EXP114_Dual_3seed"] = eval_T2(sc3, "dual", wq_star)
    master["Task2_s4"]["EXP114_Dual+SigmaDrift"] = eval_T2(sc5, "dual", wq_star, variant="drift")
    master["Task2_s4"]["EXP114_Dual+transfer"] = eval_T2(sc5, "dual", wq_star, variant="transfer")
    sc3.clear()
    scB.clear()
    sc5.clear()
    for task in master:
        for arm, rows in master[task].items():
            log(f"{task} {arm}: hS m1={rows['mice1']['hybrid_S']:.2f} m2={rows['mice2']['hybrid_S']:.2f} "
                f"preT1={mean_mice(rows,'Top1_pct'):.1f} R100={mean_mice(rows,'R100_pct'):.1f}")
    h3 = {t: mean_mice(master[t]["EXP114_Dual_3seed"], "hybrid_S") for t in master}
    h5 = {t: mean_mice(master[t]["EXP114_Dual_STANDALONE"], "hybrid_S") for t in master}
    log(f"3-seed vs 5-seed Dual hybrid_S: T3 {h3['Task3_R1']:.3f} vs {h5['Task3_R1']:.3f} | "
        f"T2 {h3['Task2_s4']:.3f} vs {h5['Task2_s4']:.3f}")
    report["seed_ensemble"] = dict(hybrid_3seed=h3, hybrid_5seed=h5)

    # REAL Exact PNG (closed bank memo) — T3 14448 trials, T2 4816 trials
    per_session_png = {}
    gt_t3 = np.tile(ids, len(TR_SESSIONS))
    for arm in ("Base_KRR_Dual", "EXP114_Dual_STANDALONE"):
        per_session_png[arm] = {}
        for m in MICE:
            agg = master["Task3_R1"][arm][m]
            pred_cat = np.concatenate(agg["preds"])
            assert len(pred_cat) == 7224 and len(gt_t3) == 7224
            png, sc_arr = exact_png_mean(pred_cat, gt_t3)
            agg["exact_PNG"] = png
            sess_means = sc_arr.reshape(len(TR_SESSIONS), G).mean(1)
            agg["exact_PNG_sessions"] = {f"s{s}": float(sess_means[i]) for i, s in enumerate(TR_SESSIONS)}
            for i, s in enumerate(TR_SESSIONS):
                per_session_png[arm][f"{m}_s{s}"] = float(sess_means[i])
            assert abs(png - agg["hybrid_S"]) > 0.5, f"ANTI-SHORTCUT FAIL T3 {arm} {m}: png={png} hS={agg['hybrid_S']}"
            assert agg["mean_per_session_unique"] >= 600, (arm, m, agg["mean_per_session_unique"])
            log(f"T3 {arm} {m}: PNG={png:.2f} hS={agg['hybrid_S']:.2f} uniq/sess={agg['mean_per_session_unique']:.0f}")
            agg2 = master["Task2_s4"][arm][m]
            png2, _ = exact_png_mean(agg2["pred"], ids)
            agg2["exact_PNG"] = png2
            assert abs(png2 - agg2["hybrid_S"]) > 0.5, f"ANTI-SHORTCUT FAIL T2 {arm} {m}: png={png2} hS={agg2['hybrid_S']}"
            assert agg2["mean_per_session_unique"] >= 600, (arm, m, agg2["mean_per_session_unique"])
            log(f"T2 {arm} {m}: PNG={png2:.2f} hS={agg2['hybrid_S']:.2f} uniq={agg2['mean_per_session_unique']:.0f}")
        CTX.memo.save()
    gate("anti_shortcut_unique_png_vs_hybrid", True, "|PNG-hybrid_S|>0.5 and mean_per_session_unique>=600 on Base_KRR_Dual & EXP114_Dual")

    # NegCtrl: shuffled templates, 500 queries, assert PNG <= 14.5
    rng_neg = np.random.default_rng(114)
    neg_ix = np.sort(rng_neg.choice(G, size=500, replace=False))
    shuf = rng_neg.permutation(G)
    m = "mice1"
    a = AS_final[m]
    Lq_n = exact_quad_ll(a.Qq3[0][neg_ix], Tq5[m][shuf], a.A3[0])
    r_n = np.maximum(Tp5[m][shuf], 0.01) * np.clip((a.gain[0] + 1e-3) / (a.pool + 1e-3), 0.25, 4.0)[None]
    Lp_n = gain_ll_numpy(a.Qp3[0][neg_ix], r_n, a.w6)
    Ln_n, _ = global_norm(combine("dual", Lp_n, Lq_n, wq_star))
    x = Ln_n - Ln_n.mean(1, keepdims=True)
    scale = max(float(np.median(x.std(1))) * TAU_T3, 1e-5)
    kernel = np.exp(np.clip((x - x.max(1, keepdims=True)) / scale, -60, 0))
    P = (kernel / kernel.sum(1, keepdims=True)).astype(np.float32)
    pred_neg = ids[(P @ util.T).argmax(1)]
    neg_png, _ = exact_png_mean(pred_neg, ids[neg_ix])
    assert neg_png <= 14.5, neg_png
    gate("NegCtrl_Shuffled_500", True, f"exact_PNG={neg_png:.2f} <= 14.5")
    report["NegCtrl_exact_PNG"] = neg_png
    CTX.memo.save()

    eval_wall = time.time() - tE

    # ───── Tables ─────
    def png_mean_task(task, arm):
        return 0.5 * (master[task][arm]["mice1"]["exact_PNG"] + master[task][arm]["mice2"]["exact_PNG"])

    print("\n=== TABLE 1: Step 0 physics (preT1/postT1/R100/hybrid_S, mice mean) ===", flush=True)
    for arm in arms:
        t3 = fmt_row(step0["Task3_R1"][arm]) if arm in step0["Task3_R1"] else "n/a"
        t2 = fmt_row(step0["Task2_s4"][arm]) if arm in step0["Task2_s4"] else "n/a"
        print(f"{arm:34s} | T3 {t3:24s} | T2 {t2:24s}", flush=True)

    print("\n=== TABLE 2: Pre-run & Stage A gates ===", flush=True)
    for k, v in report["gates"].items():
        print(f"  {v['status']}  {k}: {v['detail']}", flush=True)
    print(f"  Stage A best_epoch m1={ep1} m2={ep2} w_quad*={wq_to_json(wq_star)}", flush=True)
    for w, row in stage_a["w_quad_table"].items():
        print(f"    w_quad={w:>5s}: inner T3 hS={row['T3_hS']:.2f} T2 hS={row['T2_hS']:.2f} score={row['score']:.2f}", flush=True)

    print("\n=== TABLE 3: Master official Fold-0 standalone ===", flush=True)
    print(
        f"{'task':9s} | {'model':26s} | {'m1 preT1/R20/R100 post':24s} | {'m2 preT1/R20/R100 post':24s} | "
        f"{'hybrid_S m1/m2/mean':20s} | {'REAL_PNG m1/m2/mean':22s}",
        flush=True,
    )
    for task, ref, ref70 in (("Task3_R1", EXP112_PNG["T3"], EXP70_T3), ("Task2_s4", EXP112_PNG["T2"], EXP70_T2_1)):
        for arm, rows in master[task].items():
            m1, m2 = rows["mice1"], rows["mice2"]
            hm = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
            png_s = ""
            if "exact_PNG" in m1:
                pm = 0.5 * (m1["exact_PNG"] + m2["exact_PNG"])
                png_s = f"{m1['exact_PNG']:5.2f}/{m2['exact_PNG']:5.2f}/{pm:5.2f}"
            print(
                f"{task:9s} | {arm:26s} | "
                f"{m1['Top1_pct']:4.1f}/{m1['R20_pct']:5.1f}/{m1['R100_pct']:5.1f} {m1['Top1_post_pct']:5.1f} | "
                f"{m2['Top1_pct']:4.1f}/{m2['R20_pct']:5.1f}/{m2['R100_pct']:5.1f} {m2['Top1_post_pct']:5.1f} | "
                f"{m1['hybrid_S']:5.2f}/{m2['hybrid_S']:5.2f}/{hm:5.2f} | {png_s:22s}",
                flush=True,
            )
        print(f"  refs {task}: EXP112 PNG={ref:.2f}  exp70/T2_1={ref70:.3f}", flush=True)

    print("\n=== TABLE 4: Per-session T3 REAL Exact PNG vs EXP112 & exp70 ===", flush=True)
    exp112_rep = json.loads((ROOT / "runs/exp112_aligned9u_twin/REPORT_exp112_tl.json").read_text())
    exp112_ps = exp112_rep["per_session_png"]["EXP112_9U_STANDALONE"]
    for arm in ("Base_KRR_Dual", "EXP114_Dual_STANDALONE"):
        for m in MICE:
            for s in TR_SESSIONS:
                png = per_session_png[arm][f"{m}_s{s}"]
                e112 = float(exp112_ps[f"{m}_s{s}"])
                e70 = EXP70_SESS[m][s]
                print(f"{arm:26s} {m}_s{s}: PNG={png:5.2f} | EXP112={e112:5.2f} ({png-e112:+.2f}) | exp70={e70:5.2f} ({png-e70:+.2f})", flush=True)

    # ───── Verdict ─────
    d_t3, d_t2 = png_mean_task("Task3_R1", "EXP114_Dual_STANDALONE"), png_mean_task("Task2_s4", "EXP114_Dual_STANDALONE")
    b_t3, b_t2 = png_mean_task("Task3_R1", "Base_KRR_Dual"), png_mean_task("Task2_s4", "Base_KRR_Dual")
    beats_base = (d_t3 > b_t3) and (d_t2 > b_t2)
    beats_112 = (d_t3 > EXP112_PNG["T3"]) and (d_t2 > EXP112_PNG["T2"])
    clears = (d_t3 >= 21.5) or (d_t2 >= 37.5)
    if beats_base and beats_112 and clears:
        verdict = "PROMOTE_TO_RUNPOD_SCALE"
    elif (d_t3 > EXP112_PNG["T3"]) or (d_t2 > EXP112_PNG["T2"]) or (d_t3 > b_t3) or (d_t2 > b_t2):
        verdict = "ITERATE"
    else:
        verdict = "KILL"
    wall_total = time.time() - t_all
    print(
        f"\n=== TABLE 5: Wall-time + verdict ===\n"
        f"  step0={step0_wall:.0f}s stageA={stage_a.get('wall', 0):.0f}s stageB={stage_b_wall:.0f}s eval={eval_wall:.0f}s total={wall_total:.0f}s\n"
        f"  EXP114 Dual PNG: T3={d_t3:.3f} T2={d_t2:.3f}\n"
        f"  Base_KRR_Dual  PNG: T3={b_t3:.3f} T2={b_t2:.3f}\n"
        f"  EXP112 PNG refs : T3={EXP112_PNG['T3']:.2f} T2={EXP112_PNG['T2']:.2f}  (exp70 T3={EXP70_T3} T2_1={EXP70_T2_1})\n"
        f"  beats_Base_KRR_Dual(both)={beats_base} beats_EXP112(both)={beats_112} clears(>=21.5 T3 or >=37.5 T2)={clears}\n"
        f"VERDICT = {verdict}",
        flush=True,
    )

    assert ALLOW_KAGGLE_SUBMIT is False
    report.update(
        dict(
            master=master,
            per_session_png=per_session_png,
            png_summary=dict(
                exp114_T3=d_t3, exp114_T2=d_t2, base_dual_T3=b_t3, base_dual_T2=b_t2,
                exp112_T3=EXP112_PNG["T3"], exp112_T2=EXP112_PNG["T2"],
                exp70_T3=EXP70_T3, exp70_T2_1=EXP70_T2_1,
            ),
            w_quad_star=wq_to_json(wq_star),
            best_epoch=dict(m1=ep1, m2=ep2),
            verdict=verdict,
            wall=dict(step0=step0_wall, stage_a=stage_a.get("wall"), stage_b=stage_b_wall, eval=eval_wall, total=wall_total),
        )
    )
    atomic_json(REPORT_PATH, report)
    print(f"\n=== STOP wall={wall_total:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)
    print(f"wrote {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
