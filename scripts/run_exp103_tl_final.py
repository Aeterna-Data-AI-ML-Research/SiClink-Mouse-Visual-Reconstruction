#!/usr/bin/env python3
"""EXP103_TL_FINAL — <=60s local CPU ceiling audit. No Hungarian / PNG / torch / training."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.linalg import solve

# No torch, no linear_sum_assignment
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import GaussianEncoder, add_evidence, signed_templates
from scripts.exp32_day_mixture import evidence
from scripts.exp32_promoted import read_recording
from scripts.exp50_temporal_filters import time_bank, time_components, project
from scripts.run_exp29_gain39_timing import gain_ll
from siclink.exp28_krr_assign.features import krr, reliability, WINDOWS as NF_WINDOWS
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds

OUT = ROOT / "runs/exp103_ceiling_map"
OUT.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
WINS74 = [(3, 7), (7, 11), (11, 16), (16, 23)]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|tl] {msg}", flush=True)


def wall(t0: float) -> float:
    return time.time() - t0


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if l.startswith(start_pat) or start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def corr_col(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-column Pearson corr; a,b (G,C)."""
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    num = (a * b).sum(0)
    out = np.zeros(a.shape[1], np.float64)
    m = den > 1e-12
    out[m] = num[m] / den[m]
    return out


def corr_vec(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / den) if den > 1e-12 else 0.0


def hybrid(L, ids, util, S, tau=0.17):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred = ids[(P @ util.T).argmax(1)]
    return float(S[pred, ids].mean()), P


def topk_stats(scores, y_local, S, ids, shipped_pred_ids=None, shipped_scores=None):
    """scores (N,C) local-index logits/posteriors; y_local (N,) in 0..C-1."""
    order = np.argsort(-scores, 1)
    out = {}
    for k, name in ((1, "Top-1%"), (5, "R@5%"), (20, "R@20%"), (100, "R@100%")):
        out[name] = float((order[:, :k] == y_local[:, None]).any(1).mean() * 100.0)
    pred = order[:, 0]
    out["shipped_hybrid_S"] = float(S[ids[pred], ids[y_local]].mean())
    if shipped_scores is not None:
        out["shipped_hybrid_S"] = float(np.mean(shipped_scores))
    if shipped_pred_ids is not None:
        base_pred = shipped_pred_ids
        base_ocf = S[base_pred, ids[y_local]]
    else:
        base_pred = ids[pred]
        base_ocf = S[base_pred, ids[y_local]]
    for K in (5, 20, 100):
        hit = (order[:, :K] == y_local[:, None]).any(1)
        ocf = np.where(hit, 100.0, base_ocf)
        out[f"Oracle_ExactID_in_Top{K}"] = float(ocf.mean())
        out[f"Oracle_hit_rate_Top{K}"] = float(hit.mean())
    return out


def view_no_torch(fit, query, kernel, session, baseline=True):
    """Copy of exp35.view without importing torch."""
    gaussian = GaussianEncoder(fit, kernel)
    means = [x.mean(1) for x in fit]
    z = 2 * np.sqrt(query + 0.375)
    if session is None:
        variance = z.mean(1).var(0) + z.var(1, ddof=1).mean(0) * (1 / fit[0].shape[1] - 1 / query.shape[1])
        features = (z.mean(1) - z.mean((0, 1))) / np.sqrt(np.maximum(variance, 0.08**2))
        template = 0.75 * gaussian.kt + 0.25 * gaussian.pooled
        if baseline:
            m = np.mean(means, axis=0)
            rates = 0.75 * krr(m, kernel)[0] + 0.25 * m
            counts = query.sum(1)
            rates *= np.clip((counts.mean(0) / query.shape[1] + 0.001) / (rates.mean(0) + 0.001), 0.25, 4)
            w = reliability(m, np.mean([x[:, 0] for x in fit], axis=0), kernel, power=0.75)
            logits = add_evidence(gain_ll(counts, rates, w), evidence(fit, query, kernel, w))
    else:
        features = (z.mean(1) - gaussian.gains[session]) / gaussian.scales[session]
        template = 0.5 * (signed_templates(gaussian.standard[session].mean(1), kernel)[0] + gaussian.kt)
        if baseline:
            gain = [np.maximum(m.mean(0), 0.001) for m in means]
            pool = krr(np.mean([m / g for m, g in zip(means, gain)], 0), kernel)[0]
            rates = 0.5 * (krr(means[session], kernel)[0] + pool * gain[session])
            w = reliability(means[session], fit[session][:, 0], kernel, power=0.5)
            logits = add_evidence(gain_ll(query[:, 0], rates, w), gaussian.likelihood(query, session, False, w))
    return features.astype("f"), template.astype("f"), logits if baseline else None


def score_time_gamma(days, filt, query, kernel, session, gamma_krr=0.75):
    """score_time with configurable KRR blend: mean = γ*KRR(m)+(1-γ)*m."""
    xs = [project(x, filt) for x in days]
    obs = project(query, filt)
    means = []
    cov = []
    for x in xs:
        m = x.mean(1)
        means.append(m - m.mean(0))
        e = (x - m[:, None]).reshape(-1, m.shape[1])
        cov.append(e.T @ e / (len(m) * (x.shape[1] - 1)))
    weights = np.ones(len(xs)) / len(xs)
    if session is not None:
        weights *= 0.5
        weights[session] += 0.5
    m = np.tensordot(weights, np.array(means), 1)
    c = np.tensordot(weights, np.array(cov), 1)
    mean = float(gamma_krr) * signed_templates(m, kernel)[0] + (1.0 - float(gamma_krr)) * m
    x = obs.mean(1)
    x = x - (x.mean(0) if session is None else xs[session].mean((0, 1)))
    c = 0.55 * c + 0.45 * np.diag(c.diagonal()) + max(0.025, 0.2 * np.median(c.diagonal())) * np.eye(len(c))
    return x @ solve(c, mean.T, assume_a="pos")


def anscombe_windows(raw_GRUT, wins):
    out = [raw_GRUT[..., a:b].sum(-1) for a, b in wins]
    return np.sqrt(np.stack(out, -1) + 0.375).astype(np.float32)


def r2v2_mean_p90(X):  # (G,4,F)
    a = X[:, :2].mean(1).reshape(X.shape[0], -1)
    b = X[:, 2:].mean(1).reshape(X.shape[0], -1)
    rs = corr_col(a, b)
    return float(np.nanmean(rs)), float(np.nanpercentile(rs, 90))


def describe_arr(name, arr):
    arr = np.asarray(arr)
    amin = float(np.min(arr))
    amax = float(np.max(arr))
    nnz = float((arr > amin + 1e-6).mean()) if arr.size else 0.0
    if arr.ndim == 2:
        med_row_std = float(np.median(arr.std(1)))
    elif arr.ndim == 1:
        med_row_std = float(np.std(arr))
    else:
        med_row_std = float("nan")
    print(
        f"  {name}: shape={arr.shape} dtype={arr.dtype} min={amin:.6g} max={amax:.6g} "
        f"nnz_frac={nnz:.4f} med_row_std={med_row_std:.6g}",
        flush=True,
    )
    return dict(shape=list(arr.shape), dtype=str(arr.dtype), min=amin, max=amax, nnz_frac=nnz, med_row_std=med_row_std)


def main():
    t_all = time.time()
    report = dict(experiment="EXP103_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False, steps={})

    # ─── Step 0 ───
    t0 = time.time()
    print("=== STEP0 Pre-Flight & Engine ===", flush=True)
    oof_path = ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz"
    S_path = ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz"
    assert oof_path.exists(), oof_path
    assert S_path.exists(), S_path
    oof = np.load(oof_path)
    S = np.load(S_path)["S"]
    print("T2_1 cache:", oof_path, "keys=", list(oof.files), flush=True)
    pre = {"T2_1": {}, "exp70": {}, "S": describe_arr("hybrid_S", S)}
    for m in MICE:
        pre["T2_1"][m] = describe_arr(f"L_base_{m}", oof[f"L_base_{m}"])

    for m in MICE:
        p70 = ROOT / f"runs/exp70_union_reranker/f0_{m}.npz"
        assert p70.exists(), p70
        z = np.load(p70)
        print(f"exp70 {m}: keys={list(z.files)}", flush=True)
        pre["exp70"][m] = {k: describe_arr(f"exp70_{m}.{k}", z[k]) for k in z.files}
        # HARD: no dense score matrix in exp70 cache
        mat_keys = [k for k in z.files if np.asarray(z[k]).ndim == 2 and min(np.asarray(z[k]).shape) >= 2408]
        if mat_keys:
            raise RuntimeError(f"Unexpected dense exp70 matrices: {mat_keys}")
        print(
            f"  EXP70_NO_DENSE_SCORE_MATRIX: using cached vectors + "
            f".cache_tmp/exp93_freespace/t3_posteriors.npz P_{m} for Top-K ranking",
            flush=True,
        )

    P3 = np.load(ROOT / ".cache_tmp/exp93_freespace/t3_posteriors.npz")
    for m in MICE:
        describe_arr(f"t3_posterior_P_{m}", P3[f"P_{m}"])

    print_snip(ROOT / "scripts/exp35_residual_metric.py", "def view(", 20, "view")
    print_snip(ROOT / "scripts/exp32_gaussian.py", "def signed_templates(", 8, "signed_templates")
    print_snip(ROOT / "scripts/exp32_gaussian.py", "def likelihood(", 18, "Σ likelihood")
    print_snip(ROOT / "scripts/exp50_temporal_filters.py", "def score_time(", 16, "score_time")
    print_snip(ROOT / "scripts/exp73_t2.py", "def transfer(", 12, "transfer")
    print_snip(ROOT / "scripts/exp32_expected_ocf.py", "def posterior(", 12, "posterior")
    print_snip(ROOT / "scripts/exp70_union_reranker.py", "def design(", 14, "exp70 design")
    print_snip(ROOT / "scripts/exp70_union_reranker.py", "def rescore(", 14, "exp70 rescore")

    cov_note = (
        "Σ inverted in GaussianEncoder.likelihood is joint (D,D) over D=U*T_windows "
        "(Anscombe+z flattened), NOT per-bin (U,U) nor per-unit (T,T). "
        "Reg: 0.6*cov+0.4*diag+0.03*I. score_time cov is (P,P) over GEV temporal components. "
        "time_bank windows: centers arange(1,25,3) → 8 temporal filters (σ=1.65)."
    )
    print(f"Σ_STRUCTURE: {cov_note}", flush=True)
    report["steps"]["step0"] = dict(preflight=pre, cov_structure=cov_note, wall=wall(t0))
    log(f"Step0 wall={wall(t0):.2f}s")

    # ─── shared data ───
    t_load = time.time()
    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    ker = {
        k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k]
        for k in ("K_tt", "K_ct", "K_inv", "lam", "HA", "HB")
    }
    ker["lam"] = float(np.asarray(ker["lam"]))

    # T2_1 parity
    hyb_t21 = {}
    for m in MICE:
        h, _ = hybrid(oof[f"L_base_{m}"], ids, util, S)
        hyb_t21[m] = h
        print(f"T2_1 hybrid_S {m}={h:.3f}", flush=True)
    assert abs(hyb_t21["mice1"] - 48.837) < 0.05, hyb_t21
    assert abs(hyb_t21["mice2"] - 35.249) < 0.05, hyb_t21

    raw_cache = ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz"
    if raw_cache.exists():
        z = np.load(raw_cache)
        raw = {m: [z[f"{m}_s{i}"] for i in range(4)] for m in MICE}
        log(f"raw load (cache) wall={wall(t_load):.2f}s")
    else:
        raw = {}
        for mouse in MICE:
            raw[mouse] = []
            for s in [*ids_f.train_sessions, ids_f.heldout_session]:
                e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == s)
                raw[mouse].append(read_recording(root, e)[0][ids])
        np.savez_compressed(
            raw_cache,
            **{f"{m}_s{i}": raw[m][i] for m in MICE for i in range(4)},
        )
        log(f"raw load+cache wall={wall(t_load):.2f}s")

    # ─── Step 1 ───
    t1 = time.time()
    print("\n=== STEP1 SNR-Matched T2 + LOO-KRR FEV ===", flush=True)
    ceil = {m: {} for m in MICE}
    fev = {m: {} for m in MICE}

    # LOO hat matrix once
    K = np.asarray(ker["K_tt"], np.float64)
    lam = float(ker["lam"])
    H = K @ np.linalg.inv(K + lam * np.eye(len(K)))
    I_H = np.eye(len(K)) - H
    diag = np.diag(I_H).copy()
    assert np.all(np.abs(diag) > 1e-10)

    for mouse in MICE:
        r = raw[mouse]
        train12 = r[:3]
        profiles = [x[:, :3].reshape(-1, *x.shape[-2:]).mean(0) for x in train12]
        fit3, _ = zip(*(time_bank(x[:, :3], p) for x, p in zip(train12, profiles)))
        fit12, _ = zip(
            *(time_bank(x, x.reshape(-1, *x.shape[-2:]).mean(0)) for x in train12)
        )
        q23, _ = time_bank(r[3][:, [2, 3]], np.mean(profiles, 0))

        _, _, LA = view_no_torch(list(fit12), q23, ker, None)
        hA, _ = hybrid(LA, ids, util, S)

        fit_b, _ = time_bank(r[0][:, [0, 1]], profiles[0])
        _, _, LB = view_no_torch([fit_b], q23, ker, None)
        hB, _ = hybrid(LB, ids, util, S)

        fit_c, _ = time_bank(r[3][:, [0, 1]], r[3][:, [0, 1]].reshape(-1, *r[3].shape[-2:]).mean(0))
        _, _, LC = view_no_torch([fit_c], q23, ker, None)
        hC, _ = hybrid(LC, ids, util, S)

        m_emp = fit_c.mean(1)
        m_krr = signed_templates(m_emp, ker)[0]
        Qc = q23.mean(1)
        Qc = (Qc - Qc.mean(0)) / np.maximum(Qc.std(0), 1e-4)
        Tk = (m_krr - m_krr.mean(0)) / np.maximum(m_krr.std(0), 1e-4)
        LCk = (Qc / np.maximum(np.linalg.norm(Qc, axis=1, keepdims=True), 1e-8)) @ (
            Tk / np.maximum(np.linalg.norm(Tk, axis=1, keepdims=True), 1e-8)
        ).T
        hCk, _ = hybrid(LCk.astype(np.float32), ids, util, S)

        ceil[mouse] = dict(
            T2_1_cached_R4=hyb_t21[mouse],
            A_CrossDay_12rep_q23=hA,
            B_CrossDay_2rep_s1=hB,
            C_SameDay_ZeroDrift_2rep_emp=hC,
            C_SameDay_ZeroDrift_2rep_krr=hCk,
        )
        log(f"{mouse} ceil A={hA:.2f} B={hB:.2f} Cemp={hC:.2f} Ckrr={hCk:.2f}")

        # FEV via analytical LOO-KRR on s1 4-rep channels (time_bank regular)
        p1 = r[0].reshape(-1, *r[0].shape[-2:]).mean(0)
        f1, _ = time_bank(r[0], p1)  # G,4,D
        y01 = f1[:, [0, 1]].mean(1)
        y23 = f1[:, [2, 3]].mean(1)
        y4 = f1.mean(1)
        r2 = corr_col(y01, y23)
        rho4 = np.where(r2 > -0.999, 2 * r2 / (1 + r2), 0.0)
        # LOO: Y_loo = Y - ((I-H)@Y)/diag(I-H)
        Y = y4.astype(np.float64)
        Yc = Y - Y.mean(0, keepdims=True)
        resid = I_H @ Yc
        Y_loo = Yc - resid / diag[:, None]
        r_loo = corr_col(Y_loo, Yc)
        # cross-day
        p4 = r[3].reshape(-1, *r[3].shape[-2:]).mean(0)
        f4, _ = time_bank(r[3], p4)
        y_s4 = f4.mean(1).astype(np.float64)
        y_s4c = y_s4 - y_s4.mean(0, keepdims=True)
        # KRR on s123 mean of day means
        ys = []
        for day in r[:3]:
            pd = day.reshape(-1, *day.shape[-2:]).mean(0)
            fd, _ = time_bank(day, pd)
            ys.append(fd.mean(1))
        y_s123 = np.mean(ys, 0).astype(np.float64)
        y_s123c = y_s123 - y_s123.mean(0, keepdims=True)
        Y_krr = H @ y_s123c
        r_emp = corr_col(y_s123c, y_s4c)
        r_krr = corr_col(Y_krr, y_s4c)

        active = r2 >= 0.05
        pct = float(active.mean() * 100)
        fev_c = np.zeros_like(r2)
        fev_c[active] = (r_loo[active] ** 2) / np.maximum(rho4[active], 1e-8)
        w = np.maximum(rho4, 0)
        w = np.where(active, w, 0)
        w = w / max(w.sum(), 1e-12)
        rho_cross = np.zeros_like(r2)
        rho_cross[active] = (r_emp[active] ** 2) / np.maximum(rho4[active], 1e-8)
        ratio = np.zeros_like(r2)
        ratio[active] = (r_krr[active] ** 2) / np.maximum(r_emp[active] ** 2, 1e-4)
        fev[mouse] = dict(
            pct_active=pct,
            FEV_median=float(np.median(fev_c[active])),
            FEV_wmean=float((fev_c * w).sum()),
            rho_cross_median=float(np.median(rho_cross[active])),
            rho_cross_wmean=float((rho_cross * w).sum()),
            cross_ratio_median=float(np.median(ratio[active])),
            cross_ratio_wmean=float((ratio * w).sum()),
        )
        log(f"{mouse} FEV med={fev[mouse]['FEV_median']:.3f} active={pct:.1f}%")

    print("\n-- SNR-Matched Ceiling (query=s4 reps{2,3}) --", flush=True)
    print(f"{'arm':40s} | {'mice1':>8} | {'mice2':>8} | {'mean':>8}", flush=True)
    for arm in (
        "T2_1_cached_R4",
        "A_CrossDay_12rep_q23",
        "B_CrossDay_2rep_s1",
        "C_SameDay_ZeroDrift_2rep_emp",
        "C_SameDay_ZeroDrift_2rep_krr",
    ):
        a, b = ceil["mice1"][arm], ceil["mice2"][arm]
        print(f"{arm:40s} | {a:8.3f} | {b:8.3f} | {0.5*(a+b):8.3f}", flush=True)
    print("\n-- LOO-KRR FEV --", flush=True)
    print(f"{'metric':28s} | {'mice1':>8} | {'mice2':>8}", flush=True)
    for k in ("pct_active", "FEV_median", "FEV_wmean", "rho_cross_median", "cross_ratio_median"):
        print(f"{k:28s} | {fev['mice1'][k]:8.3f} | {fev['mice2'][k]:8.3f}", flush=True)
    report["steps"]["step1"] = dict(ceiling=ceil, fev=fev, wall=wall(t1))
    log(f"Step1 wall={wall(t1):.2f}s")

    # ─── Step 2 ───
    t2 = time.time()
    print("\n=== STEP2 T3 Oracle + Residual Signal ===", flush=True)
    assign = {}
    for mouse in MICE:
        z70 = np.load(ROOT / f"runs/exp70_union_reranker/f0_{mouse}.npz")
        P = P3[f"P_{mouse}"].astype(np.float32)  # 7224,2408
        assert P.shape == (7224, 2408)
        # Map truth global ids → local 0..2407
        truth = z70["truth"].astype(np.int64)
        pred = z70["pred"].astype(np.int64)
        # local index via ids
        id_to_loc = {int(g): i for i, g in enumerate(ids)}
        y_local = np.array([id_to_loc[int(t)] for t in truth], np.int64)
        # EU for ranking (shipped-style)
        EU = P @ util.T
        stats = topk_stats(
            EU,
            y_local,
            S,
            ids,
            shipped_pred_ids=pred,
            shipped_scores=z70["score"],
        )
        # also Top-1 from exp70 pred
        stats["exp70_Top1_pct"] = float((pred == truth).mean() * 100)
        stats["exp70_score_mean"] = float(z70["score"].mean())
        assign[mouse] = stats
        log(f"{mouse} T3 Top1={stats['Top-1%']:.2f}% OracleT20={stats['Oracle_ExactID_in_Top20']:.2f}")

    print("\n-- T3 Oracle (EU from cached P; shipped=exp70) --", flush=True)
    print(f"{'metric':32s} | {'mice1':>8} | {'mice2':>8} | {'mean':>8}", flush=True)
    for k in (
        "Top-1%",
        "R@5%",
        "R@20%",
        "R@100%",
        "shipped_hybrid_S",
        "Oracle_ExactID_in_Top5",
        "Oracle_ExactID_in_Top20",
        "Oracle_ExactID_in_Top100",
        "exp70_Top1_pct",
    ):
        a, b = assign["mice1"][k], assign["mice2"][k]
        print(f"{k:32s} | {a:8.3f} | {b:8.3f} | {0.5*(a+b):8.3f}", flush=True)

    # Template sensitivity s1 rep3
    templ = {}
    for mouse in MICE:
        r = raw[mouse]
        # train days for filters: s1 reps0-2 as fit day0; also multi-day
        # exp74 T3 style: fit s1..s3 with 3 reps, query each day rep3 — here only s1 rep3
        train = [x[:, :3] for x in r[:3]]
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
        fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
        filters = time_components(days, "t3")
        q, y = time_bank(r[0][:, 3:4], profiles[0])
        rows = {}
        # R=1 query requires session!=None path (evidence needs >=2 query reps)
        for name, gamma, days_use, fit_use, sess in (
            ("3rep_emp_only", 0.0, days[:1], fit[:1], 0),
            ("KRR_only", 1.0, days[:1], fit[:1], 0),
            ("exp74_default", 0.75, days, fit, 0),
        ):
            L = add_evidence(
                view_no_torch(list(fit_use), q, ker, sess)[2],
                score_time_gamma(days_use, filters, y, ker, sess, gamma),
                0.35,
            )
            P = posterior(L.astype(np.float32), 0.36)
            EU = P @ util.T
            pred = EU.argmax(1)
            yloc = np.arange(2408)
            rows[name] = dict(
                **{f"R@{k}%": float((np.argsort(-EU, 1)[:, :k] == yloc[:, None]).any(1).mean() * 100) for k in (1, 100)},
                hybrid_S=float(S[ids[pred], ids].mean()),
            )
        # 15rep oracle: s1 reps0-2 + s2..s4 all 4 reps (no s1 rep3)
        days15 = []
        fit15 = []
        # s1 :3
        f0, d0 = time_bank(r[0][:, :3], profiles[0])
        fit15.append(f0)
        days15.append(d0)
        for di in range(1, 4):
            p = r[di].reshape(-1, *r[di].shape[-2:]).mean(0)
            fi, di_ = time_bank(r[di], p)
            fit15.append(fi)
            days15.append(di_)
        filt15 = time_components(days15, "t3")
        L = add_evidence(
            view_no_torch(fit15, q, ker, 0)[2],
            score_time_gamma(days15, filt15, y, ker, 0, 0.75),
            0.35,
        )
        P = posterior(L.astype(np.float32), 0.36)
        EU = P @ util.T
        pred = EU.argmax(1)
        yloc = np.arange(2408)
        rows["15rep_all4days_oracle"] = dict(
            **{f"R@{k}%": float((np.argsort(-EU, 1)[:, :k] == yloc[:, None]).any(1).mean() * 100) for k in (1, 100)},
            hybrid_S=float(S[ids[pred], ids].mean()),
        )
        templ[mouse] = rows
        log(f"{mouse} templ default={rows['exp74_default']['hybrid_S']:.2f} oracle15={rows['15rep_all4days_oracle']['hybrid_S']:.2f}")

    print("\n-- s1 Template Sensitivity hybrid_S --", flush=True)
    print(f"{'arm':28s} | {'mice1':>8} | {'mice2':>8} | {'mean':>8}", flush=True)
    for arm in ("3rep_emp_only", "KRR_only", "exp74_default", "15rep_all4days_oracle"):
        a, b = templ["mice1"][arm]["hybrid_S"], templ["mice2"][arm]["hybrid_S"]
        print(f"{arm:28s} | {a:8.3f} | {b:8.3f} | {0.5*(a+b):8.3f}", flush=True)

    # Residual / ISI / noise on s1
    resid = {}
    for mouse in MICE:
        e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == "session1")
        raw10 = raw[mouse][0]
        U = raw10.shape[2]
        coarse = anscombe_windows(raw10, WINS74)
        rows = {
            "coarse_exp74_r2v2_mean_p90": r2v2_mean_p90(coarse),
            "bin10ms_r2v2_mean_p90": r2v2_mean_p90(np.sqrt(raw10 + 0.375)),
        }
        c5 = ROOT / f".cache_tmp/exp102_t3_cleanroom/counts5ms_{mouse}_f0.npy"
        assert c5.exists(), c5
        counts5 = np.load(c5, mmap_mode="r")[0]  # s1 G,4,U,50
        X5 = np.log1p(np.asarray(counts5, np.float32))
        rows["bin5ms_r2v2_mean_p90"] = r2v2_mean_p90(X5)
        # residual 5ms ⊥ coarse (shared W per unit)
        resid5 = np.empty_like(X5)
        for u in range(U):
            C = coarse[:, :, u, :].reshape(-1, 4)
            Y = X5[:, :, u, :].reshape(-1, 50)
            W = np.linalg.solve(C.T @ C + 1e-3 * np.eye(4), C.T @ Y)
            resid5[:, :, u, :] = (Y - C @ W).reshape(2408, 4, 50)
        rows["residual_5ms_r2v2_mean_p90"] = r2v2_mean_p90(resid5)

        # Vectorized ISI<4ms (=120 samples @30kHz)
        d = np.load(root / e["path"])
        tp, ss, ui = d["trial_ptr"], d["spike_samples"], d["unit_index"]
        tgt = d["target"]
        by = defaultdict(list)
        for ti, t in enumerate(tgt):
            by[int(t)].append(ti)
        n_samp = 256
        rng = np.random.default_rng(0)
        sample_g = rng.choice(ids, size=n_samp, replace=False)
        burst = np.zeros((n_samp, 4, U), np.float32)
        for gi, gid in enumerate(sample_g):
            for ri, ti in enumerate(by[int(gid)][:4]):
                a, b_ = int(tp[ti]), int(tp[ti + 1])
                ssi = ss[a:b_].astype(np.int64)
                uui = ui[a:b_]
                order = np.argsort(uui * (ss.max() + 1) + ssi, kind="mergesort")
                ssi, uui = ssi[order], uui[order]
                same = uui[1:] == uui[:-1]
                isi = np.diff(ssi)
                hit = same & (isi < 120)
                if hit.any():
                    np.add.at(burst[gi, ri], uui[:-1][hit], 1)
        ba, bb = burst[:, :2].mean(1), burst[:, 2:].mean(1)
        rb = [corr_vec(ba[:, u], bb[:, u]) for u in range(U)]
        rows["burst_ISI4ms_r2v2_mean_p90"] = (float(np.nanmean(rb)), float(np.nanpercentile(rb, 90)))
        tot = burst.sum(2, keepdims=True)
        burst_res = burst.copy()
        for u in range(U):
            for rep in range(4):
                x = tot[:, rep, 0]
                y = burst[:, rep, u]
                if x.std() < 1e-8:
                    continue
                A = np.vstack([x, np.ones_like(x)]).T
                coef, *_ = np.linalg.lstsq(A, y, rcond=None)
                burst_res[:, rep, u] = y - A @ coef
        ba, bb = burst_res[:, :2].mean(1), burst_res[:, 2:].mean(1)
        rb2 = [corr_vec(ba[:, u], bb[:, u]) for u in range(U)]
        rows["burst_residual_r2v2_mean_p90"] = (float(np.nanmean(rb2)), float(np.nanpercentile(rb2, 90)))

        # Noise PCs via e.T @ e (top 25)
        X = np.sqrt(raw10 + 0.375)
        E = (X - X.mean(1, keepdims=True)).reshape(2408 * 4, -1).astype(np.float64)
        E -= E.mean(0)
        # subsample features if huge
        if E.shape[1] > 600:
            E = E[:, rng.choice(E.shape[1], 600, replace=False)]
        G = E.T @ E
        evals = np.linalg.eigvalsh(G)[::-1]
        evals = np.maximum(evals, 0)
        frac = evals / evals.sum()
        csum = np.cumsum(frac)
        rows["noise_pc_var_explained"] = {f"top{k}": float(csum[k - 1]) for k in (1, 3, 5, 10, 25)}
        resid[mouse] = rows
        log(f"{mouse} resid5={rows['residual_5ms_r2v2_mean_p90']} noise5={rows['noise_pc_var_explained']['top5']:.3f}")

    print("\n-- Residual signal --", flush=True)
    for m in MICE:
        r = resid[m]
        print(
            f"{m}: coarse={r['coarse_exp74_r2v2_mean_p90']} fine5={r['bin5ms_r2v2_mean_p90']} "
            f"resid5={r['residual_5ms_r2v2_mean_p90']} burst={r['burst_ISI4ms_r2v2_mean_p90']} "
            f"burst_res={r['burst_residual_r2v2_mean_p90']} noisePC={r['noise_pc_var_explained']}",
            flush=True,
        )
    report["steps"]["step2"] = dict(assign=assign, template=templ, residual=resid, wall=wall(t2))
    log(f"Step2 wall={wall(t2):.2f}s")

    # ─── Step 3 ───
    t3 = time.time()
    print("\n=== STEP3 Pure Neural Public SNR ===", flush=True)
    part3 = {}
    for fold in (4, 5):
        z = np.load(ROOT / f".cache_tmp/exp84_v3/cache_decode_f{fold}.npz")
        ids_u = z["unseen"].astype(np.int64)
        assert len(ids_u) == 340
        feats = {m: [] for m in MICE}
        for s in ("session1", "session2", "session3", "session4"):
            for mouse in MICE:
                e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == s)
                arr = read_recording(root, e)[0][ids_u]
                feats[mouse].append(anscombe_windows(arr, NF_WINDOWS))
        part3[f"fold{fold}"] = {}
        for mouse in MICE:
            cos2 = []
            for fs in feats[mouse]:
                a = fs[:, :2].mean(1).reshape(340, -1)
                b = fs[:, 2:].mean(1).reshape(340, -1)
                a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
                b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
                cos2.append(float((a * b).sum(1).mean()))
            stack = np.stack(feats[mouse], 0)
            A = stack[:, :, :2].mean((0, 2)).reshape(340, -1)
            B = stack[:, :, 2:].mean((0, 2)).reshape(340, -1)
            A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
            B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
            part3[f"fold{fold}"][mouse] = dict(
                CV_2v2_mean=float(np.mean(cos2)),
                CV_B_R16_8v8=float((A * B).sum(1).mean()),
            )

    pub = {}
    for mouse in MICE:
        paths = sorted((root / "test" / "task1" / mouse).glob("*.npz"))
        assert len(paths) >= 4, paths
        cos_list = []
        for p in paths[:4]:
            e = next(x for x in blocks if x["mouse"] == mouse and Path(x["path"]).name == p.name)
            U = int(e["n_units"])
            d = load_block(p, U, windows=[(i, i + 1) for i in range(25)])
            assert np.unique(np.diff(d["gp"])).tolist() == [20]
            X = d["X"].reshape(340, 20, U, 25)
            A = anscombe_windows(X[:, :10], NF_WINDOWS).mean(1).reshape(340, -1)
            B = anscombe_windows(X[:, 10:], NF_WINDOWS).mean(1).reshape(340, -1)
            A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
            B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
            cos_list.append(float((A * B).sum(1).mean()))
        pub[mouse] = dict(Public_R20_10v10_mean=float(np.mean(cos_list)), n_sessions=len(cos_list))

    # summary table
    print(f"{'metric':28s} | {'mice1':>8} | {'mice2':>8}", flush=True)
    c2_m1 = 0.5 * (part3["fold4"]["mice1"]["CV_2v2_mean"] + part3["fold5"]["mice1"]["CV_2v2_mean"])
    c2_m2 = 0.5 * (part3["fold4"]["mice2"]["CV_2v2_mean"] + part3["fold5"]["mice2"]["CV_2v2_mean"])
    c8_m1 = 0.5 * (part3["fold4"]["mice1"]["CV_B_R16_8v8"] + part3["fold5"]["mice1"]["CV_B_R16_8v8"])
    c8_m2 = 0.5 * (part3["fold4"]["mice2"]["CV_B_R16_8v8"] + part3["fold5"]["mice2"]["CV_B_R16_8v8"])
    print(f"{'CV_R4_2v2':28s} | {c2_m1:8.4f} | {c2_m2:8.4f}", flush=True)
    print(f"{'CV_B_R16_8v8':28s} | {c8_m1:8.4f} | {c8_m2:8.4f}", flush=True)
    print(f"{'Public_R20_10v10':28s} | {pub['mice1']['Public_R20_10v10_mean']:8.4f} | {pub['mice2']['Public_R20_10v10_mean']:8.4f}", flush=True)
    report["steps"]["step3"] = dict(cv=part3, public=pub, wall=wall(t3))
    log(f"Step3 wall={wall(t3):.2f}s")

    report["wall_total"] = wall(t_all)
    (OUT / "REPORT_exp103_tl.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nWALL_TOTAL={report['wall_total']:.2f}s", flush=True)
    print("ALLOW_KAGGLE_SUBMIT=False STOP", flush=True)
    if report["wall_total"] > 60:
        print(f"WARNING: exceeded 60s budget by {report['wall_total']-60:.1f}s", flush=True)


if __name__ == "__main__":
    main()
