#!/usr/bin/env python3
"""EXP103_V2_CEILING_AND_RESIDUAL_AUDIT — <90s local CPU, hybrid_S only, zero PNG."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.linalg import svd
from scipy.optimize import linear_sum_assignment

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import signed_templates
from scripts.exp32_promoted import read_recording
from scripts.exp35_residual_metric import view
from scripts.exp50_temporal_filters import time_bank, time_components, score_time
from scripts.exp32_gaussian import add_evidence
from siclink.exp28_krr_assign.features import krr, krr_half, WINDOWS as NF_WINDOWS
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds

OUT = ROOT / "runs/exp103_ceiling_map"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp103_ceiling_map"
CACHE.mkdir(parents=True, exist_ok=True)

MICE = ("mice1", "mice2")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e103] {msg}", flush=True)


def hybrid(L, ids, util, S, tau=0.17):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred = ids[(P @ util.T).argmax(1)]
    return float(S[pred, ids].mean()), P


def topk(L, y, ks=(1, 5, 20, 100)):
    order = np.argsort(-L, 1)
    out = {}
    for k in ks:
        out[f"R@{k}"] = float((order[:, :k] == y[:, None]).any(1).mean())
    out["top1"] = out["R@1"]
    return out


def print_snip(path: Path, start_pat: str, n: int, tag: str):
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if l.startswith(start_pat) or start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def corr_vec(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / den) if den > 1e-12 else 0.0


def anscombe_windows_raw(raw_GRUT, wins):
    """raw (G,R,U,Tbins) → (G,R,U,nwin) sqrt counts."""
    out = [raw_GRUT[..., a:b].sum(-1) for a, b in wins]
    return np.sqrt(np.stack(out, -1) + 0.375).astype(np.float32)


def main():
    t_all = time.time()
    report = dict(experiment="EXP103_V2_CEILING_AND_RESIDUAL_AUDIT", ALLOW_KAGGLE_SUBMIT=False, parts={})

    # ═══════════════ PART 1 ═══════════════
    t1 = time.time()
    print("=== PART1 Engine Mechanics ===", flush=True)
    print_snip(ROOT / "scripts/exp35_residual_metric.py", "def view(", 26, "view")
    print_snip(ROOT / "scripts/exp32_gaussian.py", "def signed_templates(", 12, "signed_templates")
    print_snip(ROOT / "scripts/exp32_gaussian.py", "def likelihood(", 24, "GaussianEncoder.likelihood / Σ")
    print_snip(ROOT / "scripts/exp50_temporal_filters.py", "def score_time(", 20, "score_time")
    print_snip(ROOT / "scripts/exp73_t2.py", "def transfer(", 15, "transfer")
    print_snip(ROOT / "scripts/exp32_expected_ocf.py", "def posterior(", 14, "posterior")
    print_snip(ROOT / "scripts/exp70_union_reranker.py", "def design(", 18, "exp70 design Top-200")
    print_snip(ROOT / "scripts/exp70_union_reranker.py", "def rescore(", 16, "exp70 rescore")

    # Covariance structure statement from code
    cov_note = (
        "GaussianEncoder.likelihood (session=None / T2): cov is (D,D) over flattened feature dim D=U*T_windows "
        "after Anscombe+z; residuals reshape (-1,D) → full joint Σ over (U×T) channels, NOT per-bin (U,U) nor per-unit (T,T). "
        "Regularization: 0.6*cov + 0.4*diag + 0.03*I. score_time: cov is (P,P) over projected temporal components P≈3*U "
        "(per-unit 3 GEVs), jointly across units' temporal filters."
    )
    print(f"Σ_STRUCTURE: {cov_note}", flush=True)

    z70 = np.load(ROOT / "runs/exp70_union_reranker/f0_mice1.npz")
    exp70_sparse_note = (
        f"Cached f0_mice1.npz has NO dense logits — keys={list(z70.files)}; score shape={z70['score'].shape}. "
        "Live path: design() takes Top-200(base) ∪ Top-200(other) → ≤400 candidates/row of 2408 "
        f"(density ≤ {400/2408*100:.1f}%). rescore writes only into those columns; matrix is sparse Top-200 union."
    )
    print(f"EXP70_SPARSITY: {exp70_sparse_note}", flush=True)
    report["parts"]["part1"] = dict(cov_structure=cov_note, exp70_sparsity=exp70_sparse_note, wall=time.time() - t1)
    log(f"Part1 wall={time.time()-t1:.1f}s")

    # ═══════════════ shared data ═══════════════
    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    blocks = json.loads((root / "catalog.json").read_text())["blocks"]
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    oof = np.load(ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz")
    assert np.array_equal(oof["ids"].astype(np.int64), ids)
    ker = {k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k] for k in ("K_tt", "K_ct", "K_inv", "lam", "HA", "HB")}
    ker["lam"] = float(np.asarray(ker["lam"]))

    # T2_1 parity
    hyb_t21 = {}
    for m in MICE:
        h, _ = hybrid(oof[f"L_base_{m}"], ids, util, S)
        hyb_t21[m] = h
        print(f"T2_1 hybrid_S {m}={h:.3f}", flush=True)
    assert abs(hyb_t21["mice1"] - 48.837) < 0.05, hyb_t21
    assert abs(hyb_t21["mice2"] - 35.249) < 0.05, hyb_t21

    # load raw once
    t_load = time.time()
    raw = {}
    for mouse in MICE:
        raw[mouse] = []
        for s in [*ids_f.train_sessions, ids_f.heldout_session]:
            e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == s)
            raw[mouse].append(read_recording(root, e)[0][ids])
    log(f"raw load wall={time.time()-t_load:.1f}s")

    # ═══════════════ PART 2 ═══════════════
    t2 = time.time()
    print("\n=== PART2 SNR-Matched T2 Ceiling + FEV ===", flush=True)
    part2_ceil = {m: {} for m in MICE}
    part2_fev = {m: {} for m in MICE}

    for mouse in MICE:
        r = raw[mouse]  # [s1,s2,s3,s4]
        # templates
        train3 = [x[:, :3] for x in r[:3]]  # 3 reps × 3 days like exp74 T2
        train12 = r[:3]  # all 4 reps
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train3]
        fit3, days3 = zip(*(time_bank(x, p) for x, p in zip(train3, profiles)))
        # query ALWAYS s4 reps {2,3}
        q23, y23 = time_bank(r[3][:, [2, 3]], np.mean(profiles, 0))

        # A: CrossDay 12rep (use 4-rep days as fit for max SNR templates)
        fit12, _ = zip(*(time_bank(x, p) for x, p in zip(train12, [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train12])))
        _, _, LA = view(list(fit12), q23, ker, None)
        hA, _ = hybrid(LA, ids, util, S)
        # also T2_1-style 3rep→R4 full s4 for SNR slope
        q4, _ = time_bank(r[3], np.mean(profiles, 0))
        _, _, L_R4 = view(list(fit3), q4, ker, None)
        hR4, _ = hybrid(L_R4, ids, util, S)

        # B: CrossDay matched N — s1 reps 0,1 only
        fit_b, _ = time_bank(r[0][:, [0, 1]], profiles[0])
        _, _, LB = view([fit_b], q23, ker, None)
        hB, _ = hybrid(LB, ids, util, S)

        # C: SameDay ZeroDrift — s4 reps 0,1 → query 2,3
        fit_c, _ = time_bank(r[3][:, [0, 1]], r[3][:, [0, 1]].reshape(-1, *r[3].shape[-2:]).mean(0))
        _, _, LC = view([fit_c], q23, ker, None)
        hC, _ = hybrid(LC, ids, util, S)
        # KRR-smoothed same-day templates
        m_emp = fit_c.mean(1)  # G,D
        m_krr = signed_templates(m_emp, ker)[0]
        # score via gain_ll style: use view path with synthetic single-rep query equal mean — approximate cosine
        # Replace: gaussian on same-day with KRR means by scoring query against KRR templates via Mahalanobis from view internals
        # Fast proxy: cosine on Anscombe features
        Qc = q23.mean(1)
        Qc = (Qc - Qc.mean(0)) / np.maximum(Qc.std(0), 1e-4)
        Tk = (m_krr - m_krr.mean(0)) / np.maximum(m_krr.std(0), 1e-4)
        LCk = (Qc / np.maximum(np.linalg.norm(Qc, axis=1, keepdims=True), 1e-8)) @ (
            Tk / np.maximum(np.linalg.norm(Tk, axis=1, keepdims=True), 1e-8)
        ).T
        hCk, _ = hybrid(LCk.astype(np.float32), ids, util, S)

        # D: Oracle same+cross — fit = s1..s3 (3rep) + s4 reps01
        fit_d = list(fit3) + [fit_c]
        _, _, LD = view(fit_d, q23, ker, None)
        hD, _ = hybrid(LD, ids, util, S)

        part2_ceil[mouse] = dict(
            A_CrossDay_12rep_q23=hA,
            A_CrossDay_3rep_qR4_SNR_slope=hR4,
            B_CrossDay_2rep_s1=hB,
            C_SameDay_ZeroDrift_2rep_emp=hC,
            C_SameDay_ZeroDrift_2rep_krr=hCk,
            D_Oracle_SamePlusCross=hD,
            T2_1_cached_R4=hyb_t21[mouse],
        )
        log(f"{mouse} ceil A={hA:.2f} B={hB:.2f} Cemp={hC:.2f} Ckrr={hCk:.2f} D={hD:.2f} R4={hR4:.2f}")

        # FEV on s1..s3, 4 reps, channels from time_bank regular features mean
        # Use day0 (s1) 4-rep for within-day; cross to s4
        p1 = r[0].reshape(-1, *r[0].shape[-2:]).mean(0)
        f1, _ = time_bank(r[0], p1)  # G,4,D
        y01 = f1[:, [0, 1]].mean(1)
        y23 = f1[:, [2, 3]].mean(1)
        y4 = f1.mean(1)
        # r_2v2 per channel
        G, D = y4.shape
        r2 = np.zeros(D)
        for c in range(D):
            r2[c] = corr_vec(y01[:, c], y23[:, c])
        active = r2 >= 0.05
        pct_active = float(100 * active.mean())
        rho4 = np.where(active, 2 * r2 / (1 + r2 + 1e-12), np.nan)
        # 5-fold glyph OOF KRR
        folds = np.array_split(np.random.default_rng(103).permutation(G), 5)
        krr_oof = np.zeros_like(y4)
        for va in folds:
            fit_ix = np.setdiff1d(np.arange(G), va)
            krr_oof[va] = krr_half(y4, fit_ix, ker)[va]
        r_in = np.zeros(D)
        for c in range(D):
            r_in[c] = corr_vec(krr_oof[:, c], y4[:, c]) if active[c] else np.nan
        fev = (r_in**2) / np.maximum(rho4, 1e-6)
        # cross-day
        p4 = r[3].reshape(-1, *r[3].shape[-2:]).mean(0)
        f4, _ = time_bank(r[3], p4)
        y4_s4 = f4.mean(1)
        # emp cross: mean s123 vs s4
        y_s123 = np.mean([time_bank(r[i], r[i].reshape(-1, *r[i].shape[-2:]).mean(0))[0].mean(1) for i in range(3)], 0)
        krr_s123, _ = krr(y_s123, ker)
        r_krr_x = np.zeros(D)
        r_emp_x = np.zeros(D)
        for c in range(D):
            if not active[c]:
                r_krr_x[c] = r_emp_x[c] = np.nan
                continue
            r_krr_x[c] = corr_vec(krr_s123[:, c], y4_s4[:, c])
            r_emp_x[c] = corr_vec(y_s123[:, c], y4_s4[:, c])
        ratio = (r_krr_x**2) / np.maximum(r_emp_x**2, 1e-4)
        rho_cross = (r_emp_x**2) / np.maximum(rho4, 1e-6)
        w = np.clip(rho4, 0, None)
        w = np.where(active, w, 0)
        w = w / (w.sum() + 1e-12)

        def med(x):
            return float(np.nanmedian(x[active]))

        def wmean(x):
            xx = np.where(active, x, 0)
            return float(np.nansum(xx * w))

        part2_fev[mouse] = dict(
            pct_active=pct_active,
            FEV_median=med(fev),
            FEV_wmean=wmean(fev),
            r_krr_in_median=med(r_in),
            rho4_median=med(rho4),
            cross_ratio_median=med(ratio),
            cross_ratio_wmean=wmean(ratio),
            rho_cross_median=med(rho_cross),
            rho_cross_wmean=wmean(rho_cross),
        )
        log(f"{mouse} FEV med={part2_fev[mouse]['FEV_median']:.3f} wmean={part2_fev[mouse]['FEV_wmean']:.3f} active={pct_active:.1f}%")

    print("\n-- SNR-Matched Ceiling (query=s4 reps{2,3}) hybrid_S --", flush=True)
    print(f"{'arm':40s} | {'mice1':>8} | {'mice2':>8} | {'mean':>8}", flush=True)
    for arm in (
        "T2_1_cached_R4",
        "A_CrossDay_3rep_qR4_SNR_slope",
        "A_CrossDay_12rep_q23",
        "B_CrossDay_2rep_s1",
        "C_SameDay_ZeroDrift_2rep_emp",
        "C_SameDay_ZeroDrift_2rep_krr",
        "D_Oracle_SamePlusCross",
    ):
        a, b = part2_ceil["mice1"][arm], part2_ceil["mice2"][arm]
        print(f"{arm:40s} | {a:8.3f} | {b:8.3f} | {0.5*(a+b):8.3f}", flush=True)
    print("\n-- Active-unit FEV --", flush=True)
    print(f"{'metric':28s} | {'mice1':>8} | {'mice2':>8}", flush=True)
    for k in ("pct_active", "FEV_median", "FEV_wmean", "cross_ratio_median", "rho_cross_median"):
        print(f"{k:28s} | {part2_fev['mice1'][k]:8.3f} | {part2_fev['mice2'][k]:8.3f}", flush=True)
    report["parts"]["part2"] = dict(ceiling=part2_ceil, fev=part2_fev, wall=time.time() - t2)
    log(f"Part2 wall={time.time()-t2:.1f}s")

    # ═══════════════ PART 3 ═══════════════
    t3 = time.time()
    print("\n=== PART3 T3 Assignment + Residual Spike Signal ===", flush=True)
    part3_assign = {m: {} for m in MICE}
    for mouse in MICE:
        r = raw[mouse][:3]  # s1..s3
        train = [x[:, :3] for x in r]
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
        fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
        filters = time_components(days, "t3")
        Ls = []
        ys = []
        for j in range(3):
            q, y = time_bank(r[j][:, 3:4], profiles[j])
            L = add_evidence(view(list(fit), q, ker, j)[2], score_time(days, filters, y, ker, j), 0.35)
            Ls.append(L.astype(np.float32))
            ys.append(np.arange(2408, dtype=np.int64))
        L = np.concatenate(Ls, 0)  # 7224,2408 dense
        y = np.concatenate(ys, 0)
        dens = float(np.isfinite(L).mean())
        # Sinkhorn MUST be square per session block (2408×2408), never on 7224×2408
        P_blocks, EU_blocks = [], []
        for b in range(3):
            Pb = posterior(Ls[b], 0.36)
            P_blocks.append(Pb)
            EU_blocks.append(Pb @ util.T)
        P = np.concatenate(P_blocks, 0)
        EU = np.concatenate(EU_blocks, 0)

        rows = {}
        pred = L.argmax(1)
        rows["raw_argmax"] = {**topk(L, y), "hybrid_S_OCF": float(S[ids[pred], ids[y]].mean())}
        pred = P.argmax(1)
        rows["sinkhorn_argmax"] = {**topk(np.log(P + 1e-30), y), "hybrid_S_OCF": float(S[ids[pred], ids[y]].mean())}
        pred_h = np.zeros(7224, np.int64)
        for b in range(3):
            sl = slice(b * 2408, (b + 1) * 2408)
            ri, ci = linear_sum_assignment(-L[sl])
            pred_h[sl] = ci[np.argsort(ri)]
        rows["hungarian_hard"] = {
            "top1": float((pred_h == y).mean()),
            "R@5": float((np.argsort(-L, 1)[:, :5] == y[:, None]).any(1).mean()),
            "R@20": float((np.argsort(-L, 1)[:, :20] == y[:, None]).any(1).mean()),
            "R@100": float((np.argsort(-L, 1)[:, :100] == y[:, None]).any(1).mean()),
            "hybrid_S_OCF": float(S[ids[pred_h], ids[y]].mean()),
        }
        pred = EU.argmax(1)
        rows["sinkhorn_mbr"] = {**topk(EU, y), "hybrid_S_OCF": float(S[ids[pred], ids[y]].mean())}
        pred_he = np.zeros(7224, np.int64)
        for b in range(3):
            sl = slice(b * 2408, (b + 1) * 2408)
            ri, ci = linear_sum_assignment(-EU[sl])
            pred_he[sl] = ci[np.argsort(ri)]
        rows["hungarian_expected_ocf"] = {
            "top1": float((pred_he == y).mean()),
            "R@5": float((np.argsort(-EU, 1)[:, :5] == y[:, None]).any(1).mean()),
            "R@20": float((np.argsort(-EU, 1)[:, :20] == y[:, None]).any(1).mean()),
            "R@100": float((np.argsort(-EU, 1)[:, :100] == y[:, None]).any(1).mean()),
            "hybrid_S_OCF": float(S[ids[pred_he], ids[y]].mean()),
        }
        order = np.argsort(-EU, 1)
        base_pred = EU.argmax(1)
        for K in (5, 20, 100):
            hit = (order[:, :K] == y[:, None]).any(1)
            pred_o = np.where(hit, y, base_pred)
            rows[f"Oracle_ExactID_in_Top{K}"] = {
                "hit_rate": float(hit.mean()),
                "hybrid_S_OCF": float(S[ids[pred_o], ids[y]].mean()),
            }
        z = np.load(ROOT / f"runs/exp70_union_reranker/f0_{mouse}.npz")
        rows["exp70_shipped_exactPNG_mean"] = float(z["score"].mean())
        rows["exp70_density_pct_upper"] = 400 / 2408 * 100
        rows["exp70_hungarian_skipped"] = "sparse Top-200 union — linear_sum_assignment invalid without dense fill"
        rows["dense_exp74_density_pct"] = dens * 100
        part3_assign[mouse] = rows
        log(f"{mouse} T3 dense top1={rows['raw_argmax']['top1']:.3f} mbr={rows['sinkhorn_mbr']['hybrid_S_OCF']:.2f} "
            f"oracleT20={rows['Oracle_ExactID_in_Top20']['hybrid_S_OCF']:.2f}")

    # Residual spike audit on s1 (use cached 5ms if present)
    print("\n-- Residual 5ms / Burst / Noise PCs (s1) --", flush=True)
    part3_resid = {}
    for mouse in MICE:
        e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == "session1")
        # 10ms already in raw[mouse][0]
        raw10 = raw[mouse][0]  # G,4,U,25
        U = raw10.shape[2]
        # coarse exp74-like windows on 10ms
        wins74 = [(3, 7), (7, 11), (11, 16), (16, 23)]
        coarse = anscombe_windows_raw(raw10, wins74)  # G,4,U,4
        # reliabilities at multiple bin widths via rebin of 10ms (approx) + cached 5ms
        def r2v2_feat(X):  # X G,4,F
            a, b = X[:, :2].mean(1).reshape(2408, -1), X[:, 2:].mean(1).reshape(2408, -1)
            # per-unit mean corr across features grouped by unit if possible — use overall per-col then mean
            rs = []
            for c in range(a.shape[1]):
                rs.append(corr_vec(a[:, c], b[:, c]))
            return float(np.nanmean(rs)), float(np.nanpercentile(rs, 90))

        rows = {}
        rows["coarse_exp74_r2v2_mean_p90"] = r2v2_feat(coarse)
        # 10ms bins
        rows["bin10ms_r2v2_mean_p90"] = r2v2_feat(np.sqrt(raw10 + 0.375))
        # 25ms = sum of ~2.5 bins — use 10 groups of 2-3
        edges = np.linspace(0, 25, 11).astype(int)
        wins25 = [(edges[i], edges[i + 1]) for i in range(10) if edges[i + 1] > edges[i]]
        rows["bin25ms_r2v2_mean_p90"] = r2v2_feat(anscombe_windows_raw(raw10, wins25))
        # 5ms from cache
        c5 = CACHE.parent / "exp102_t3_cleanroom" / f"counts5ms_{mouse}_f0.npy"
        if c5.exists():
            counts5 = np.load(c5)[0]  # s1: G,4,U,50
        else:
            # quick 5ms from npz
            from siclink.exp102_t3_cleanroom.data import load_5ms_session

            counts5 = load_5ms_session(root, e)[ids]
        X5 = np.log1p(counts5)  # G,4,U,50
        rows["bin5ms_r2v2_mean_p90"] = r2v2_feat(X5)
        # 2ms approx unavailable from 10ms pack — skip true 2ms; report N/A via rebin 5ms pairs
        X2approx = X5.reshape(2408, 4, U, 25, 2).sum(-1)  # fake 10ms from 5ms
        rows["bin2ms_note"] = "true 2ms skipped (no packed bank); 5ms is finest audited"
        # Residual after projecting out coarse windows from 5ms (shared W per unit across glyphs×reps)
        coarse_flat = coarse  # G,4,U,4
        resid = np.empty_like(X5)
        for u in range(U):
            C = coarse_flat[:, :, u, :].reshape(-1, 4)  # G*4,4
            Y = X5[:, :, u, :].reshape(-1, 50)  # G*4,50
            W = np.linalg.solve(C.T @ C + 1e-3 * np.eye(4), C.T @ Y)  # 4,50
            resid[:, :, u, :] = (Y - C @ W).reshape(2408, 4, 50)
        rows["residual_5ms_after_coarse_r2v2_mean_p90"] = r2v2_feat(resid)
        # ISI<4ms burst: sample 192 glyphs; vectorize unit ISI via sorted spike times
        d = np.load(root / e["path"])
        tp, ss, ui = d["trial_ptr"], d["spike_samples"], d["unit_index"]
        tgt = d["target"]
        rng = np.random.default_rng(0)
        n_samp = 192
        sample_g = rng.choice(ids, size=n_samp, replace=False)
        burst = np.zeros((n_samp, 4, U), np.float32)
        from collections import defaultdict

        by = defaultdict(list)
        for ti, t in enumerate(tgt):
            by[int(t)].append(ti)
        for gi, gid in enumerate(sample_g):
            trials = by[int(gid)][:4]
            for ri, ti in enumerate(trials):
                a, b = int(tp[ti]), int(tp[ti + 1])
                ssi = ss[a:b].astype(np.float64) / 30.0
                uui = ui[a:b]
                order = np.argsort(uui, kind="mergesort")
                ssi, uui = ssi[order], uui[order]
                # group by unit
                cuts = np.flatnonzero(np.diff(uui)) + 1
                starts = np.r_[0, cuts]
                ends = np.r_[cuts, len(uui)]
                for s0, s1 in zip(starts, ends):
                    u = int(uui[s0])
                    sm = ssi[s0:s1]
                    if sm.size >= 2:
                        burst[gi, ri, u] = np.sum(np.diff(sm) < 4.0)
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
                coef2, *_ = np.linalg.lstsq(A, y, rcond=None)
                burst_res[:, rep, u] = y - A @ coef2
        ba, bb = burst_res[:, :2].mean(1), burst_res[:, 2:].mean(1)
        rb2 = [corr_vec(ba[:, u], bb[:, u]) for u in range(U)]
        rows["burst_residual_after_count_r2v2_mean_p90"] = (float(np.nanmean(rb2)), float(np.nanpercentile(rb2, 90)))

        # Noise eigenspectrum on s1 single-trial residuals
        X = np.sqrt(raw10 + 0.375)  # G,4,U,25
        mu = X.mean(1, keepdims=True)
        E = (X - mu).reshape(2408 * 4, -1).astype(np.float64)
        if E.shape[1] > 800:
            col_ix = rng.choice(E.shape[1], size=800, replace=False)
            E = E[:, col_ix]
        E = E - E.mean(0)
        rs = rng.choice(E.shape[0], size=min(2400, E.shape[0]), replace=False)
        _, svals, _ = svd(E[rs], full_matrices=False)
        var = svals**2
        var = var / var.sum()
        csum = np.cumsum(var)
        rows["noise_pc_var_explained"] = {f"top{k}": float(csum[k - 1]) for k in (1, 3, 5, 10, 25)}
        part3_resid[mouse] = rows
        log(f"{mouse} resid5ms r2={rows['residual_5ms_after_coarse_r2v2_mean_p90']} noise_top5={rows['noise_pc_var_explained']['top5']:.3f}")

    print("\n-- T3 Assignment (dense exp74-style) mean hybrid --", flush=True)
    for arm in ("raw_argmax", "sinkhorn_argmax", "hungarian_hard", "sinkhorn_mbr", "hungarian_expected_ocf",
                "Oracle_ExactID_in_Top5", "Oracle_ExactID_in_Top20", "Oracle_ExactID_in_Top100"):
        vals = []
        for m in MICE:
            vals.append(part3_assign[m][arm]["hybrid_S_OCF"])
        print(f"{arm:32s} | {vals[0]:8.3f} | {vals[1]:8.3f} | {0.5*sum(vals):8.3f}", flush=True)
    print(f"exp70 density upper-bound % | {part3_assign['mice1']['exp70_density_pct_upper']:.2f}", flush=True)

    print("\n-- Residual signal --", flush=True)
    for m in MICE:
        r = part3_resid[m]
        print(
            f"{m}: coarse={r['coarse_exp74_r2v2_mean_p90']} fine5={r['bin5ms_r2v2_mean_p90']} "
            f"resid5={r['residual_5ms_after_coarse_r2v2_mean_p90']} burst={r['burst_ISI4ms_r2v2_mean_p90']} "
            f"noisePC={r['noise_pc_var_explained']}",
            flush=True,
        )
    report["parts"]["part3"] = dict(assign=part3_assign, residual=part3_resid, wall=time.time() - t3)
    log(f"Part3 wall={time.time()-t3:.1f}s")

    # ═══════════════ PART 4 ═══════════════
    t4 = time.time()
    print("\n=== PART4 Public 10v10 vs B_R16 8v8 ===", flush=True)
    part4 = {}
    # CV f4/f5 unseen neural split-half (unseen IDs from exp84 cache — fold npz may be absent)
    for fold in (4, 5):
        z = np.load(ROOT / f".cache_tmp/exp84_v3/cache_decode_f{fold}.npz")
        ids_u = z["unseen"].astype(np.int64)
        assert len(ids_u) == 340
        feats = {m: [] for m in MICE}
        for s in ("session1", "session2", "session3", "session4"):
            for mouse in MICE:
                e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == mouse and x["session"] == s)
                arr = read_recording(root, e)[0][ids_u]  # 340,4,U,25
                feats[mouse].append(anscombe_windows_raw(arr, NF_WINDOWS))  # 340,4,U,6
        part4[f"fold{fold}"] = {}
        for mouse in MICE:
            # single-session 2v2: mean over sessions of within-session 2v2 cosine
            cos_2v2 = []
            for fs in feats[mouse]:
                a = fs[:, :2].mean(1).reshape(340, -1)
                b = fs[:, 2:].mean(1).reshape(340, -1)
                a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
                b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
                cos_2v2.append(float((a * b).sum(1).mean()))
            # B_R16 8v8: pool 4 sessions × first 2 reps vs last 2
            stack = np.stack(feats[mouse], 0)  # 4,340,4,U,6
            A = stack[:, :, :2].mean((0, 2)).reshape(340, -1)
            B = stack[:, :, 2:].mean((0, 2)).reshape(340, -1)
            A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
            B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
            cos_8v8 = float((A * B).sum(1).mean())
            part4[f"fold{fold}"][mouse] = dict(CV_2v2_mean=float(np.mean(cos_2v2)), CV_B_R16_8v8=cos_8v8)

    # Public R20 10v10 — test/task1
    pub = {}
    from siclink.exp28_krr_assign.baseline import load_block

    for mouse in MICE:
        paths = sorted((root / "test" / "task1" / mouse).glob("*.npz")) if (root / "test" / "task1" / mouse).exists() else []
        if not paths:
            # catalog fallback
            paths = [
                root / x["path"]
                for x in blocks
                if x["mouse"] == mouse and x.get("task") == "task1" and x.get("split") == "test"
            ]
        cos_list = []
        for p in paths[:4]:
            e = next((x for x in blocks if x["mouse"] == mouse and Path(x["path"]).name == Path(p).name), None)
            U = e["n_units"] if e else (134 if mouse == "mice1" else 78)
            d = load_block(Path(p), U, windows=[(i, i + 1) for i in range(25)])
            assert np.unique(np.diff(d["gp"])).tolist() == [20], Path(p)
            X = d["X"].reshape(340, 20, U, 25)
            A = anscombe_windows_raw(X[:, :10], NF_WINDOWS).mean(1).reshape(340, -1)
            B = anscombe_windows_raw(X[:, 10:], NF_WINDOWS).mean(1).reshape(340, -1)
            A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
            B = B / np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-8)
            cos_list.append(float((A * B).sum(1).mean()))
        if not cos_list:
            raise RuntimeError(f"No public task1 sessions found for {mouse}")
        pub[mouse] = dict(Public_R20_10v10_mean=float(np.mean(cos_list)), n_sessions=len(cos_list))

    # L79 / L84 agreement on public-like f4 blocks as proxy if public logits missing
    L79_stats = {}
    for fold in (4, 5):
        z = np.load(ROOT / f".cache_tmp/exp84_v3/cache_decode_f{fold}.npz")
        L79 = z["logits"].astype(np.float32)
        L84p = ROOT / f".cache_tmp/exp85_stage1/L84_f{fold}_cpu.npy"
        assert L84p.exists(), L84p
        L84 = np.load(L84p).astype(np.float32)
        # scale L84 roughly
        agree = []
        maxP = []
        for bi in range(8):
            P79 = posterior(L79[bi], 0.22)
            # fuse tiny
            Lfuse = L79[bi] + 0.15 * (L84[bi] - L84[bi].mean()) * (L79[bi].std() / (L84[bi].std() + 1e-6))
            P84 = posterior(Lfuse, 0.22)
            agree.append(float((P79.argmax(1) == P84.argmax(1)).mean()))
            maxP.append(float(np.median(P79.max(1))))
        L79_stats[f"f{fold}"] = dict(L79_vs_L79L84_agree=float(np.mean(agree)), median_maxP_L79=float(np.mean(maxP)))

    part4["public"] = pub
    part4["L79_L84"] = L79_stats
    print(json.dumps(part4, indent=2), flush=True)
    report["parts"]["part4"] = dict(data=part4, wall=time.time() - t4)
    log(f"Part4 wall={time.time()-t4:.1f}s")

    report["wall_total"] = time.time() - t_all
    (OUT / "REPORT_exp103_v2.json").write_text(json.dumps(report, indent=2, default=float))
    print(f"\nWALL_TOTAL={report['wall_total']:.1f}s", flush=True)
    print("ALLOW_KAGGLE_SUBMIT=False STOP", flush=True)


if __name__ == "__main__":
    main()
