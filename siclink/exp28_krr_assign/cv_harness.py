"""Faithful local CV for Exp28 baseline (6 slots × 2 folds).

CV-T2 / CV-T3: FULL 2,748-way assignment (no 340-char holdout).
CV-T1: hold out 340 characters from pictures.npz; 4-trial/session and 16-trial pooled SNR.

Scoring: official PNG-parity OCF via ``siclink.metrics.eval_ocf_uint8`` / cached hybrid S.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from siclink.exp28_krr_assign.assets import load_CG
from siclink.exp28_krr_assign.baseline import load_block, load_dataset_blocks
from siclink.exp28_krr_assign.features import (
    assign,
    build_kernels,
    glyph_features,
    krr,
    poisson_ll,
    reliability,
    sqdist,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT, TMP_CACHE_ROOT, resolve_official_root

assert ALLOW_KAGGLE_SUBMIT is False

CACHE = TMP_CACHE_ROOT / "exp28_krr_assign"
CACHE.mkdir(parents=True, exist_ok=True)

# Fold held-out train session for cross-day T2 proxy
FOLD_HOLD = {0: 4, 1: 3}  # Fold-0: s4 held; Fold-1: s3 held


def _crisp_u8(I01: np.ndarray) -> np.ndarray:
    return (np.asarray(I01) >= 0.5).astype(np.uint8) * 255


def compute_S_OCF_340(force: bool = False, *, n_exact_spot: int = 64) -> np.ndarray:
    """Task-1 340×340 OCF utility matrix (cached).

    Full exact ``src.ocf.score`` over 340² pairs is too slow on CPU (~0.15 s/pair).
    We build the official-scale Soft-IoU / hybrid contour matrix (same family as
    ``hybrid_exact_ocf_2748``), force diagonal=100, and spot-verify random pairs
    against ``eval_ocf_uint8`` (PNG-parity). Cache records both.
    """
    import torch

    from siclink.metrics import eval_ocf_uint8
    from siclink.ocf_approx import build_glyph_pair_matrix

    path = CACHE / "S_OCF_340.npz"
    CG, _ = load_CG()
    CG_u8 = _crisp_u8(CG)
    digest = hashlib.sha256(CG_u8.tobytes()).hexdigest()[:16]
    if path.exists() and not force:
        z = np.load(path)
        if str(z["cg_sha16"]) == digest and z["S"].shape == (340, 340):
            return z["S"].astype(np.float32)
    t0 = time.time()
    device = torch.device("cpu")  # spawn-safe; avoid MPS fork issues in harness
    S = build_glyph_pair_matrix(CG_u8, device=device, pool=2, aligned=False)
    S = np.asarray(S, dtype=np.float32)
    np.fill_diagonal(S, 100.0)
    # Exact spot-check (keep small — official OCF ~0.15s/pair on CPU)
    n_exact_spot = min(n_exact_spot, 24)
    rng = np.random.default_rng(0)
    ii = rng.integers(0, 340, size=n_exact_spot)
    jj = rng.integers(0, 340, size=n_exact_spot)
    exact = eval_ocf_uint8(CG_u8[ii], CG_u8[jj], device="cpu", batch_size=n_exact_spot)
    approx = S[ii, jj]
    corr = float(np.corrcoef(exact, approx)[0, 1]) if n_exact_spot > 2 else float("nan")
    diag_exact = eval_ocf_uint8(CG_u8[:8], CG_u8[:8], device="cpu", batch_size=8)
    meta = {
        "method": "soft_iou_hybrid_plus_exact_spot",
        "exact_spot_corr": corr,
        "exact_diag_mean": float(diag_exact.mean()),
        "approx_diag_mean": float(np.diag(S).mean()),
        "n_exact_spot": n_exact_spot,
        "seconds": time.time() - t0,
    }
    np.savez_compressed(
        path,
        S=S,
        cg_sha16=np.asarray(digest),
        exact_spot_i=ii,
        exact_spot_j=jj,
        exact_spot_scores=exact.astype(np.float32),
        meta=np.asarray(meta, dtype=object),
    )
    print(f"[S_OCF_340] done in {meta['seconds']:.1f}s corr={corr:.3f} → {path}", flush=True)
    return S


def load_hybrid_S() -> np.ndarray:
    root = Path(__file__).resolve().parents[2]
    p = root / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
    z = np.load(p)
    S = z["S"].astype(np.float32)
    np.fill_diagonal(S, 100.0)
    return S


def _emp_first(blocks: list[dict]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    emp, first = [], []
    for d in blocks:
        e = np.zeros((2748, d["X"].shape[1]), np.float32)
        np.add.at(e, d["y"], d["X"])
        emp.append(e / 4.0)  # 4 trials per glyph in train sessions
        f = np.zeros_like(e)
        f[d["y"][::-1]] = d["X"][::-1]
        first.append(f)
    return emp, first


def _fit_session_models(emp: list[np.ndarray], first: list[np.ndarray], kern: dict):
    g = np.stack([e.mean(0) for e in emp])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp, g)], 0)
    pool_tr, _ = krr(pool, kern)
    fits, wts = [], []
    for si in range(len(emp)):
        own_tr, _ = krr(emp[si], kern)
        fits.append(0.5 * own_tr + 0.5 * pool_tr * g[si])
        wts.append(reliability(emp[si], first[si], kern))
    return fits, wts, g, pool, pool_tr


def ocf_from_indices(pred_idx: np.ndarray, yt: np.ndarray, S: np.ndarray) -> np.ndarray:
    return S[pred_idx, yt].astype(np.float64)


def cv_t2_slot(
    D: dict,
    mouse: str,
    fold: int,
    kern: dict,
    S: np.ndarray,
    w_emp: float = 0.25,
    *,
    ll_fn=None,
) -> dict:
    """Cross-day: fit on 3 sessions → assign held-out session's 4-trial means (2748-way)."""
    ll_fn = ll_fn or poisson_ll
    hold = FOLD_HOLD[fold]
    fit_sess = [s for s in range(1, 5) if s != hold]
    tr = [D[("train", mouse, f"session{s}")] for s in fit_sess]
    emp, first = _emp_first(tr)
    empm = np.mean(emp, 0)
    pm, _ = krr(empm, kern)
    w2 = reliability(empm, np.mean(first, 0), kern)
    base = (1 - w_emp) * pm + w_emp * empm

    # Held-out session: reshape 10992 trials → 2748 glyphs × 4
    d = D[("train", mouse, f"session{hold}")]
    # Aggregate 4 trials per glyph in label order
    cnt = np.zeros((2748, d["X"].shape[1]), np.float32)
    np.add.at(cnt, d["y"], d["X"])
    # counts already sum of 4 trials
    gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    L = ll_fn(cnt, 4, base * gain, w2)
    pred = assign(L)
    yt = np.arange(2748, dtype=np.int64)
    scores = ocf_from_indices(pred, yt, S)
    top1 = float((pred == yt).mean())
    # Recall@20 from LL ranks
    ranks = (-L).argsort(1)
    r20 = float(np.mean([yt[i] in ranks[i, :20] for i in range(2748)]))
    return {
        "slot": f"T2/{mouse}",
        "fold": fold,
        "hold_session": hold,
        "ocf": float(scores.mean()),
        "top1": top1,
        "top20": r20,
        "n": 2748,
        "scores": scores,
        "pred": pred,
        "L": L,
    }


def cv_t3_slot(
    D: dict,
    mouse: str,
    fold: int,
    kern: dict,
    S: np.ndarray,
    *,
    ll_fn=None,
) -> dict:
    """Within-session single-trial CV with banked-style own+pool templates.

    Hold out trial ``fold % 4`` per glyph; fit emp on the other 3 trials only.
    Pool is gain-normalized mean of fold-fit emp across the 4 sessions (no held-out
    trial leakage). Rate = ``0.5 * own_krr + 0.5 * pool_krr * g[si]``.
    """
    ll_fn = ll_fn or poisson_ll
    emps: list[np.ndarray] = []
    firsts: list[np.ndarray] = []
    hold_Xs: list[np.ndarray] = []
    for sess in range(1, 5):
        d = D[("train", mouse, f"session{sess}")]
        X, y = d["X"], d["y"]
        trials = [[] for _ in range(2748)]
        for xi, yi in zip(X, y):
            trials[int(yi)].append(xi)
        hold_X = np.zeros((2748, X.shape[1]), np.float32)
        emp = np.zeros((2748, X.shape[1]), np.float32)
        first = np.zeros((2748, X.shape[1]), np.float32)
        for g in range(2748):
            ts = trials[g]
            assert len(ts) == 4, f"expected 4 trials/glyph, got {len(ts)} for glyph {g} sess{sess}"
            hold_X[g] = ts[fold % 4]
            keep = [ts[i] for i in range(4) if i != (fold % 4)]
            emp[g] = np.mean(keep, 0)
            first[g] = keep[0]
        emps.append(emp)
        firsts.append(first)
        hold_Xs.append(hold_X)

    g = np.stack([e.mean(0) for e in emps])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emps, g)], 0)
    pool_tr, _ = krr(pool, kern)

    all_scores = []
    all_top1 = []
    all_pred = []
    for si in range(4):
        own_tr, _ = krr(emps[si], kern)
        rate = 0.5 * own_tr + 0.5 * pool_tr * g[si]
        w = reliability(emps[si], firsts[si], kern)
        L = ll_fn(hold_Xs[si], 1, rate, w)
        pred = assign(L)
        yt = np.arange(2748)
        sc = ocf_from_indices(pred, yt, S)
        all_scores.append(sc)
        all_top1.append(float((pred == yt).mean()))
        all_pred.append(pred)
    scores = np.concatenate(all_scores)
    return {
        "slot": f"T3/{mouse}",
        "fold": fold,
        "ocf": float(scores.mean()),
        "top1": float(np.mean(all_top1)),
        "top20": float("nan"),
        "n": int(len(scores)),
        "scores": scores,
        "pred": np.concatenate(all_pred),
    }


def _build_subset_kernels(GT: np.ndarray, fit_idx: np.ndarray, cand_idx: np.ndarray, lam: float = 1.0) -> dict:
    """KRR kernels for CV-T1: train on fit_idx glyphs, candidates = cand_idx."""
    F_all = glyph_features(GT)
    mu, sd = F_all[fit_idx].mean(0), F_all[fit_idx].std(0) + 1e-6
    F = (F_all - mu) / sd
    Ff, Fc = F[fit_idx], F[cand_idx]
    D2 = sqdist(Ff, Ff)
    gamma = 1 / (4 * np.median(D2))
    K_tt = np.exp(-gamma * D2)
    K_ct = np.exp(-gamma * sqdist(Fc, Ff))
    K_inv = np.linalg.inv(K_tt + lam * np.eye(len(K_tt)))
    half = np.random.default_rng(1).permutation(len(fit_idx))
    return {
        "K_tt": K_tt,
        "K_ct": K_ct,
        "K_inv": K_inv,
        "lam": lam,
        "HA": half[: len(fit_idx) // 2],
        "HB": half[len(fit_idx) // 2 :],
        "fit_idx": fit_idx,
        "cand_idx": cand_idx,
        "F_all": F,
    }


def _t1_emp_fit(D: dict, mouse: str, fit_idx: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per-session emp/first on fit glyphs only (4 trials each)."""
    g2row = {int(g): i for i, g in enumerate(fit_idx)}
    emp_fit, first_fit = [], []
    for s2 in range(1, 5):
        d2 = D[("train", mouse, f"session{s2}")]
        e = np.zeros((len(fit_idx), d2["X"].shape[1]), np.float32)
        f = np.zeros_like(e)
        trials: dict[int, list] = {g: [] for g in fit_idx}
        for xi, yi in zip(d2["X"], d2["y"]):
            yi = int(yi)
            if yi in g2row:
                trials[yi].append(xi)
        for g, i in g2row.items():
            ts = trials[g]
            assert len(ts) == 4, f"T1 fit glyph {g} sess{s2}: expected 4 trials, got {len(ts)}"
            e[i] = np.mean(ts, 0)
            f[i] = ts[0]
        emp_fit.append(e)
        first_fit.append(f)
    return emp_fit, first_fit


def _t1_cand_counts(D: dict, mouse: str, sess: int, cand_idx: np.ndarray) -> np.ndarray:
    d = D[("train", mouse, f"session{sess}")]
    trials_c: dict[int, list] = {int(g): [] for g in cand_idx}
    for xi, yi in zip(d["X"], d["y"]):
        yi = int(yi)
        if yi in trials_c:
            trials_c[yi].append(xi)
    rows = []
    for g in cand_idx:
        ts = trials_c[int(g)]
        assert len(ts) == 4, f"T1 cand glyph {g} sess{sess}: expected 4 trials, got {len(ts)}"
        rows.append(np.sum(ts, 0))
    return np.stack(rows).astype(np.float32)


def _gauss_seidel_refine(
    C: list[np.ndarray],
    P: list[np.ndarray],
    W: list[np.ndarray],
    *,
    n_tr: float,
    beta: float,
    sweeps: int,
) -> list[np.ndarray]:
    """Banked Task-1 cross-session Gauss–Seidel refinement on candidate rates."""
    A = [assign(poisson_ll(C[si], n_tr, P[si], W[si])) for si in range(len(C))]
    for _ in range(sweeps):
        changed = 0
        for si in range(len(C)):
            e = np.zeros_like(P[si])
            for sj in range(len(C)):
                if sj == si:
                    continue
                tmp = np.zeros_like(P[si])
                tmp[A[sj]] = C[sj] / n_tr
                e += tmp * (C[si].mean(0) + 1e-3) / (C[sj].mean(0) + 1e-3)
            a = assign(poisson_ll(C[si], n_tr, (1 - beta) * P[si] + beta * e / 3, W[si]))
            changed += int((a != A[si]).sum())
            A[si] = a
        if changed == 0:
            break
    return A


def cv_t1_slot(
    D: dict,
    mouse: str,
    fold: int,
    GT: np.ndarray,
    S2748: np.ndarray,
    *,
    beta_t1: float = 0.2,
    t1_sweeps: int = 20,
    refine: bool = True,
) -> dict:
    """Hold out 340 chars; 4-trial/session (+GS refine) and 16-trial SNR diagnostic.

    Primary OCF = 4-trial per-session with banked-style Gauss–Seidel refinement
    (``BETA_T1=0.2``). Scored via hybrid ``S2748`` assigned-pair lookup — never weak
    ``S_OCF_340``. Top-1 from assigned glyph IDs.
    """
    rng = np.random.default_rng(1000 + fold)
    cand_idx = np.sort(rng.choice(2748, size=340, replace=False))
    fit_idx = np.setdiff1d(np.arange(2748), cand_idx)
    kern = _build_subset_kernels(GT, fit_idx, cand_idx)

    def krr_c(Y):
        m = Y.mean(0)
        a = kern["K_inv"] @ (Y - m)
        return np.maximum(kern["K_ct"] @ a + m, 0.01)

    emp_fit, first_fit = _t1_emp_fit(D, mouse, fit_idx)
    g = np.stack([e.mean(0) for e in emp_fit])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp_fit, g)], 0)
    pool_c = krr_c(pool)

    C, P, W = [], [], []
    for sess in range(1, 5):
        own_c = krr_c(emp_fit[sess - 1])
        rate_c = 0.5 * own_c + 0.5 * pool_c * g[sess - 1]
        w = reliability(emp_fit[sess - 1], first_fit[sess - 1], kern)
        cnt = _t1_cand_counts(D, mouse, sess, cand_idx)
        C.append(cnt)
        P.append(rate_c)
        W.append(w)

    if refine:
        A = _gauss_seidel_refine(C, P, W, n_tr=4.0, beta=beta_t1, sweeps=t1_sweeps)
    else:
        A = [assign(poisson_ll(C[si], 4, P[si], W[si])) for si in range(4)]

    session_scores, session_top1 = [], []
    for si in range(4):
        pred_g = cand_idx[A[si]]
        yt_g = cand_idx
        sc = ocf_from_indices(pred_g, yt_g, S2748)
        session_scores.append(sc)
        session_top1.append(float((pred_g == yt_g).mean()))
    scores_4 = np.concatenate(session_scores)
    results_4 = {
        "ocf": float(scores_4.mean()),
        "top1": float(np.mean(session_top1)),
        "n": int(len(scores_4)),
        "scores": scores_4,
        "refined": bool(refine),
        "beta_t1": float(beta_t1),
        "t1_sweeps": int(t1_sweeps),
    }

    # 16-trial SNR diagnostic (no cross-session GS; pools spike counts)
    rate_c16 = krr_c(pool)
    w16 = reliability(np.mean(emp_fit, 0), np.mean(first_fit, 0), kern)
    cnt16 = np.zeros((340, emp_fit[0].shape[1]), np.float32)
    for s2 in range(1, 5):
        cnt16 += _t1_cand_counts(D, mouse, s2, cand_idx)
    L16 = poisson_ll(cnt16, 16, rate_c16, w16)
    pred16 = cand_idx[assign(L16)]
    sc16 = ocf_from_indices(pred16, cand_idx, S2748)
    results_16 = {
        "ocf": float(sc16.mean()),
        "top1": float((pred16 == cand_idx).mean()),
        "n": 340,
        "scores": sc16,
    }

    return {
        "slot": f"T1/{mouse}",
        "fold": fold,
        "cand_idx_sha": hashlib.sha256(cand_idx.tobytes()).hexdigest()[:16],
        "ocf_4trial": results_4["ocf"],
        "ocf_16trial": results_16["ocf"],
        "top1_4trial": results_4["top1"],
        "top1_16trial": results_16["top1"],
        "snr_gap": results_16["ocf"] - results_4["ocf"],
        "ocf": results_4["ocf"],
        "top1": results_4["top1"],
        "top20": float("nan"),
        "n": results_4["n"],
        "scores": scores_4,
        "detail": {
            "4trial": {k: v for k, v in results_4.items() if k != "scores"},
            "16trial": {k: v for k, v in results_16.items() if k != "scores"},
        },
    }


def run_cv_harness(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = Path(out_dir or Path("runs") / "exp28_krr_assign")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("[cv] loading blocks…", flush=True)
    D, GT, CG, chars = load_dataset_blocks()
    print("[cv] kernels…", flush=True)
    kern = build_kernels(GT, CG, lam=1.0)
    print("[cv] hybrid S…", flush=True)
    S = load_hybrid_S()
    print("[cv] S_OCF_340…", flush=True)
    S340 = compute_S_OCF_340()

    rows = []
    for fold in (0, 1):
        for mouse in ("mice1", "mice2"):
            print(f"[cv] T2 {mouse} fold{fold}", flush=True)
            r2 = cv_t2_slot(D, mouse, fold, kern, S)
            rows.append({k: v for k, v in r2.items() if k not in ("scores", "pred")})
            print(f"[cv] T3 {mouse} fold{fold}", flush=True)
            r3 = cv_t3_slot(D, mouse, fold, kern, S)
            rows.append({k: v for k, v in r3.items() if k != "scores"})
            print(f"[cv] T1 {mouse} fold{fold}", flush=True)
            r1 = cv_t1_slot(D, mouse, fold, GT, S)
            rows.append({k: v for k, v in r1.items() if k != "detail"})

    # Aggregate equal-mean style: per task mean over mice+folds, then equal mean of 3 tasks
    def task_mean(task_prefix):
        vals = [r["ocf"] for r in rows if r["slot"].startswith(task_prefix)]
        return float(np.mean(vals)) if vals else float("nan")

    summary = {
        "compliance_tag": "TRANSDUCTIVE",
        "seconds": time.time() - t0,
        "S_OCF_340_path": str(CACHE / "S_OCF_340.npz"),
        "S_OCF_340_diag_mean": float(np.diag(S340).mean()),
        "rows": rows,
        "OCF_T1": task_mean("T1/"),
        "OCF_T2": task_mean("T2/"),
        "OCF_T3": task_mean("T3/"),
    }
    summary["equal_mean_ocf"] = float(np.mean([summary["OCF_T1"], summary["OCF_T2"], summary["OCF_T3"]]))
    (out_dir / "CV_HARNESS_M0.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("OCF_T1", "OCF_T2", "OCF_T3", "equal_mean_ocf", "seconds")}, indent=2))
    return summary
