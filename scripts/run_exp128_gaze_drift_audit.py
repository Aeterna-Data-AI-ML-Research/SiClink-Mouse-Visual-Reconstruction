#!/usr/bin/env python3
"""EXP128_GAZE_SHIFT_AND_DRIFT_PHYSICS_AUDIT — read-only ≤2 min local CPU ($0)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp

from scripts.exp32_expected_ocf import posterior
from scripts.exp40_portable import corrected_utility
from siclink.exp28_krr_assign.features import glyph_features, sqdist
from siclink.exp127_t3_cross_neural.gaussian import fit_sigma_inv, gaussian_ll
from siclink.exp127_t3_cross_neural.logo import dual_logo_ridge, unit_trace_gram

OUT = ROOT / "runs/exp128_gaze_drift_audit"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp128_gaze_drift_audit"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
SESS = ("session1", "session2", "session3", "session4")
SESS_IDX = {s: i for i, s in enumerate(SESS)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e128] {msg}", flush=True)


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def shift_images(imgs: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Zero-padded 2D pixel shift. NEVER circular wrap."""
    imgs = np.asarray(imgs)
    assert imgs.ndim == 3 and imgs.shape[1:] == (64, 64), imgs.shape
    if dx == 0 and dy == 0:
        out = imgs.copy()
        assert np.array_equal(out, imgs)
        return out
    out = np.zeros_like(imgs)
    h = w = 64
    # source→dest: content moves by (+dx, +dy) in (x,y)=(col,row)
    x0_src, x1_src = max(0, -dx), min(w, w - dx)
    y0_src, y1_src = max(0, -dy), min(h, h - dy)
    x0_dst, x1_dst = max(0, dx), min(w, w + dx)
    y0_dst, y1_dst = max(0, dy), min(h, h + dy)
    out[:, y0_dst:y1_dst, x0_dst:x1_dst] = imgs[:, y0_src:y1_src, x0_src:x1_src]
    # border zeros
    if dx > 0:
        assert np.all(out[:, :, :dx] == 0)
    if dx < 0:
        assert np.all(out[:, :, dx:] == 0)
    if dy > 0:
        assert np.all(out[:, :dy, :] == 0)
    if dy < 0:
        assert np.all(out[:, dy:, :] == 0)
    return out


def corr_col(a, b):
    a = np.asarray(a, np.float64) - np.mean(a, 0)
    b = np.asarray(b, np.float64) - np.mean(b, 0)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-12
    out = np.zeros(a.shape[1])
    m = den > 1e-12
    out[m] = (a[:, m] * b[:, m]).sum(0) / den[m]
    return out


def fev_wmean(y_hat, y_true, r2, active):
    rho4 = np.where(r2 > -0.999, 2 * r2 / (1 + r2), 0.0)
    r = corr_col(y_hat, y_true)
    fev = np.zeros_like(r)
    fev[active] = (r[active] ** 2) / np.maximum(rho4[active], 1e-8)
    w = np.where(active, np.maximum(rho4, 0), 0.0)
    w = w / max(w.sum(), 1e-12)
    return float((fev * w).sum()), float(np.average(r[active], weights=np.maximum(rho4[active], 1e-8)))


def r_split(Y):
    """Y (G,R,D) → per-channel split-half r."""
    G, R, D = Y.shape
    h = max(R // 2, 1)
    return np.clip(corr_col(Y[:, :h].mean(1), Y[:, h : h + h].mean(1)), 0, 1)


def flatten_y9(Y):
    # (G,R,U,9) → (G,R,U) mean over time for speed, or full flatten
    return Y.mean(-1)  # (G,R,U) — latency-averaged channels


def zscore_fit(Y, fit_reps):
    """Y (G,4,U) z-score using fit_reps."""
    mu = Y[:, fit_reps].mean((0, 1))
    sd = np.maximum(Y[:, fit_reps].std((0, 1)), 1e-3)
    return ((Y - mu) / sd).astype(np.float64)


def fit_krr_dual(F: np.ndarray, Y: np.ndarray, lam: float = 1.0):
    """F (G,Df), Y (G,D) → dual alpha, mean, gamma, F_tr."""
    F = np.asarray(F, np.float64)
    Y = np.asarray(Y, np.float64)
    mu_f = F.mean(0)
    sd_f = np.maximum(F.std(0), 1e-6)
    Fs = (F - mu_f) / sd_f
    D2 = sqdist(Fs, Fs)
    gamma = 1.0 / (2.0 * max(float(np.median(D2)), 1e-12))
    K = np.exp(-gamma * D2)
    m = Y.mean(0)
    alpha = np.linalg.solve(K + lam * np.eye(len(K)), Y - m)
    return dict(alpha=alpha, m=m, gamma=gamma, F_tr=Fs, mu_f=mu_f, sd_f=sd_f, lam=lam)


def predict_krr(enc, F_query: np.ndarray) -> np.ndarray:
    Fq = (np.asarray(F_query, np.float64) - enc["mu_f"]) / enc["sd_f"]
    D2 = sqdist(Fq, enc["F_tr"])
    K = np.exp(-enc["gamma"] * D2)
    return K @ enc["alpha"] + enc["m"]


def rank_metrics(L: np.ndarray):
    order = np.argsort(-L, 1)
    y = np.arange(len(L))
    top1 = float((order[:, 0] == y).mean() * 100)
    r20 = float((order[:, :20] == y[:, None]).any(1).mean() * 100)
    r100 = float((order[:, :100] == y[:, None]).any(1).mean() * 100)
    return top1, r20, r100


def sf_bands(pix01: np.ndarray) -> dict[str, np.ndarray]:
    """Spatial-frequency visual feature bands on (G,64,64) float01."""
    G = len(pix01)
    ink = pix01
    # SF0 4x4
    sf0 = ink.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1)
    # SF1 8x8
    sf1 = ink.reshape(G, 8, 8, 8, 8).mean((2, 4)).reshape(G, -1)
    # SF2 16x16 residual vs upsampled 8x8
    c16 = ink.reshape(G, 4, 16, 4, 16).mean((2, 4))  # (G,4,4) wait — use block 4
    # proper 16x16:
    b16 = ink.reshape(G, 16, 4, 16, 4).mean((2, 4))  # (G,16,16)
    b8 = ink.reshape(G, 8, 8, 8, 8).mean((2, 4))  # (G,8,8)
    up8 = np.repeat(np.repeat(b8, 2, 1), 2, 2)  # (G,16,16)
    sf2 = (b16 - up8).reshape(G, -1)
    # SF3 high-freq edge (σ=1 oriented energy, coarse pool)
    gxx = gaussian_filter(ink, (0, 1, 1), order=(0, 0, 2))
    gyy = gaussian_filter(ink, (0, 1, 1), order=(0, 2, 0))
    gxy = gaussian_filter(ink, (0, 1, 1), order=(0, 1, 1))
    edge = 0
    for th in np.arange(4) * np.pi / 4:
        d = np.cos(th) ** 2 * gxx + np.sin(th) ** 2 * gyy + 2 * np.sin(th) * np.cos(th) * gxy
        edge = edge + d * d
    sf3 = gaussian_filter(edge, (0, 2, 2))[:, 2::4, 2::4].reshape(G, -1)
    # SF4 full rich ≈ glyph_features
    sf4 = glyph_features(pix01.astype(np.float32))
    return {
        "SF0_Coarse4x4": sf0,
        "SF1_Coarse8x8": sf1,
        "SF2_Mid16x16": sf2,
        "SF3_HighFreq_Edge": sf3,
        "SF4_Full_Rich": sf4,
    }


def logo_predict(F, Y, lam=1.0):
    K = unit_trace_gram(F)
    return dual_logo_ridge(K, Y, lam)


def part0_ledger():
    rows = []
    reports = {
        "exp106": ROOT / "runs/exp106_cand_truth/REPORT_exp106.json",
        "exp118": ROOT / "runs/exp118_blindspot_audit/REPORT_exp118_tl.json",
        "exp119": ROOT / "runs/exp119_t1_openbank/REPORT_exp119_tl.json",
        "exp124": ROOT / "runs/exp124_30khz_ceiling/REPORT_exp124_tl.json",
        "exp125": ROOT / "runs/exp125_brainstate_monitors/REPORT_exp125_tl.json",
    }
    print("\n## Part 0 — Ledger Sync")
    for name, path in reports.items():
        if not path.exists():
            print(f"MISSING: {path}")
            rows.append(dict(exp=name, path=str(path), status="MISSING"))
            continue
        d = json.loads(path.read_text())
        if name == "exp106":
            line = f"verdict_hint={str(d.get('verdict_hint',''))[:90]} wall={d.get('wall_total')}"
        elif name == "exp118":
            tr = d.get("triggers", {})
            line = f"triggers={tr}"
        elif name == "exp119":
            line = f"verdict={d.get('verdict')} wall={d.get('wall')}"
        elif name == "exp124":
            tr = d.get("triggers", {})
            live = {k: tr[k] for k in tr if k != "evidence"}
            line = f"triggers={live} note={str(d.get('note',''))[:60]}"
        else:
            line = f"verdict={d.get('verdict')} wall_s={d.get('wall_s')}"
        print(f"{path}: {line}")
        rows.append(dict(exp=name, path=str(path), status="OK", headline=line))

    # raw npz audit
    root = load_paths().official
    expected = {"sample_ids", "group_ptr", "trial_ptr", "spike_samples", "unit_index"}
    train_extra = {"target"}
    npz_rows = []
    print("\n### Raw NPZ key check")
    for rel in (
        "train/mice1/session1.npz",
        "test/task1/mice1/session1.npz",
        "test/task2/mice1/session5.npz",
        "test/task3/mice1/session1.npz",
    ):
        p = root / rel
        if not p.exists():
            print(f"MISSING: {p}")
            npz_rows.append(dict(path=str(p), status="MISSING"))
            continue
        z = np.load(p)
        keys = set(z.files)
        exp = expected | (train_extra if rel.startswith("train/") else set())
        unexpected = sorted(keys - exp)
        missing = sorted(exp - keys)
        sp = z["spike_samples"]
        over = int((sp > 7499).sum())
        assert over == 0, (rel, over)
        print(
            f"{rel}: keys={sorted(keys)} dtypes="
            f"{{{', '.join(f'{k}:{z[k].dtype}' for k in z.files)}}} "
            f"spike_samples[min,max]=[{int(sp.min())},{int(sp.max())}] "
            f"unexpected={unexpected} spike>7499={over}"
        )
        npz_rows.append(
            dict(
                path=rel,
                keys=sorted(keys),
                shapes={k: list(z[k].shape) for k in z.files},
                dtypes={k: str(z[k].dtype) for k in z.files},
                spike_minmax=[int(sp.min()), int(sp.max())],
                unexpected=unexpected,
                missing=missing,
                spike_gt_7499=over,
            )
        )
    return rows, npz_rows


def main():
    t0 = time.time()
    ledger, npz_audit = part0_ledger()

    # Fold-0 parity
    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    ids_path = ROOT / ".cache_tmp/exp127_t3_cross_neural/ids_f0.npy"
    if not ids_path.exists():
        z1 = np.load(ROOT / "runs/exp70_union_reranker/f0_mice1.npz")
        ids = np.asarray(z1["truth"][:2408], np.int64)
    else:
        ids = np.load(ids_path)
    assert len(ids) == 2408
    train_sessions = ["session1", "session2", "session3"]
    val_session = "session4"
    assert set(train_sessions).isdisjoint({val_session})
    pix = ((img[ids] >= 128) * 255).astype(np.uint8)
    pix01 = pix.astype(np.float32) / 255.0

    # shift identity assert
    assert np.array_equal(shift_images(pix01, 0, 0), pix01)
    s = shift_images(pix01[:8], 2, -1)
    assert np.all(s[:, :, :2] == 0)  # dx=+2 → left cols zero
    assert np.all(s[:, -1, :] == 0)  # dy=-1 → bottom row zero

    # Y9 → latency-averaged (G,4,U)
    zy9 = np.load(ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz")
    Y = {}
    Y9full = {}
    for m in MICE:
        Y[m] = {}
        Y9full[m] = {}
        for sname in SESS:
            raw = zy9[f"{m}_s{SESS_IDX[sname]}"]  # G,4,U,9
            assert raw.shape[0] == 2408
            Y9full[m][sname] = raw
            Ya = flatten_y9(raw)
            Y[m][sname] = zscore_fit(Ya, [0, 1, 2])

    # utility
    u_raw = np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy")
    zc = np.load(ROOT / "runs/exp43_matrix_completion/correction_f0.npz")
    util = np.asarray(corrected_utility(u_raw, dict(zc)), np.float64)

    # ── visual features cache (unshifted + shift grid) ──
    log("Building unshifted glyph_features + shift-feature grid")
    F0 = glyph_features(pix01)
    # coarse then fine: start {-4,-2,0,2,4}^2
    coarse = [-4, -2, 0, 2, 4]
    grid = [(dx, dy) for dx in coarse for dy in coarse]
    F_shift = {(0, 0): F0}
    for dx, dy in grid:
        if (dx, dy) == (0, 0):
            continue
        key = CACHE / f"F_dx{dx}_dy{dy}.npy"
        if key.exists():
            F_shift[(dx, dy)] = np.load(key)
        else:
            Fs = glyph_features(shift_images(pix01, dx, dy).astype(np.float32))
            np.save(key, Fs)
            F_shift[(dx, dy)] = Fs
    log(f"shift feature grid ready n={len(F_shift)}")

    # ═══════════════ Part 1A ═══════════════
    log("Part 1A: cross-day gaze shift scan")

    def eval_shift_pair(m, y_train, y_test, fit_reps_tr, fit_reps_te, F_map, grid_pts):
        """Fit KRR on y_train[fit_reps_tr].mean, score on y_test[fit_reps_te].mean."""
        Ytr = y_train[:, fit_reps_tr]
        Yte = y_test[:, fit_reps_te].mean(1)
        Emp = Ytr.mean(1)
        r2 = r_split(Ytr)
        active = r2 >= 0.05
        enc = fit_krr_dual(F_map[(0, 0)], Emp, lam=1.0)
        # Sigma from train repeats
        sig = fit_sigma_inv(Ytr)
        best = None
        rows = []
        for dx, dy in grid_pts:
            mu = predict_krr(enc, F_map[(dx, dy)])
            fev, r = fev_wmean(mu, Yte, r2, active)
            L = gaussian_ll(Yte, mu, sig["Sigma_inv"])
            t1, r20, r100 = rank_metrics(L)
            row = dict(dx=dx, dy=dy, FEV=fev, r=r, Top1=t1, R20=r20, R100=r100)
            rows.append(row)
            if best is None or fev > best["FEV"]:
                best = row
        # fine ±1 around peak if not already dense
        px, py = best["dx"], best["dy"]
        fine = [(px + a, py + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (px + a, py + b) not in {(r["dx"], r["dy"]) for r in rows}]
        for dx, dy in fine:
            if abs(dx) > 6 or abs(dy) > 6:
                continue
            if (dx, dy) not in F_map:
                F_map[(dx, dy)] = glyph_features(shift_images(pix01, dx, dy).astype(np.float32))
            mu = predict_krr(enc, F_map[(dx, dy)])
            fev, r = fev_wmean(mu, Yte, r2, active)
            L = gaussian_ll(Yte, mu, sig["Sigma_inv"])
            t1, r20, r100 = rank_metrics(L)
            row = dict(dx=dx, dy=dy, FEV=fev, r=r, Top1=t1, R20=r20, R100=r100)
            rows.append(row)
            if fev > best["FEV"]:
                best = row
        z0 = next(r for r in rows if r["dx"] == 0 and r["dy"] == 0)
        return dict(
            best=best,
            at_00=z0,
            delta_FEV=best["FEV"] - z0["FEV"],
            delta_R20=best["R20"] - z0["R20"],
            n_grid=len(rows),
        )

    # Same-day positive control
    same_day = {}
    for m in MICE:
        res = eval_shift_pair(m, Y[m]["session1"], Y[m]["session1"], [0, 1], [2, 3], F_shift, grid)
        same_day[m] = dict(
            best=res["best"],
            at_00=res["at_00"],
            delta_FEV=res["delta_FEV"],
            delta_R20=res["delta_R20"],
            n_grid=res["n_grid"],
        )
        assert (res["best"]["dx"], res["best"]["dy"]) == (0, 0), (m, res["best"])
        log(f"SameDayCtrl {m}: best=({res['best']['dx']},{res['best']['dy']}) FEV={res['best']['FEV']:.4f} PASS")

    # Pairwise matrix
    pairs = [
        ("session1", "session2"),
        ("session1", "session3"),
        ("session2", "session3"),
        ("session1", "session4"),
        ("session2", "session4"),
        ("session3", "session4"),
        ("train123", "session4"),
    ]
    pair_rows = []
    for m in MICE:
        for sa, sb in pairs:
            if sa == "train123":
                # pool Emp across s1..s3 for fit; use s1 for Sigma reps structure via concat? use mean Emp of 3 sessions
                Emp = np.mean([Y[m][s][:, [0, 1, 2]].mean(1) for s in train_sessions], 0)
                # fake train tensor: use session1 reps for Sigma, Emp replaced
                Ytr = Y[m]["session1"][:, [0, 1, 2]].copy()
                # replace means — fit on Emp via KRR directly
                Yte = Y[m]["session4"][:, [0, 1, 2, 3]].mean(1)
                r2 = r_split(Y[m]["session1"][:, [0, 1, 2]])
                active = r2 >= 0.05
                enc = fit_krr_dual(F_shift[(0, 0)], Emp, lam=1.0)
                sig = fit_sigma_inv(Y[m]["session1"][:, [0, 1, 2]])
                best = None
                z0 = None
                for dx, dy in grid:
                    mu = predict_krr(enc, F_shift[(dx, dy)])
                    fev, r = fev_wmean(mu, Yte, r2, active)
                    L = gaussian_ll(Yte, mu, sig["Sigma_inv"])
                    t1, r20, r100 = rank_metrics(L)
                    row = dict(dx=dx, dy=dy, FEV=fev, r=r, Top1=t1, R20=r20, R100=r100)
                    if dx == 0 and dy == 0:
                        z0 = row
                    if best is None or fev > best["FEV"]:
                        best = row
                rec = dict(
                    mouse=m,
                    src=sa,
                    tgt=sb,
                    dx_star=best["dx"],
                    dy_star=best["dy"],
                    FEV_00=z0["FEV"],
                    FEV_star=best["FEV"],
                    delta_FEV=best["FEV"] - z0["FEV"],
                    R20_00=z0["R20"],
                    R20_star=best["R20"],
                    delta_R20=best["R20"] - z0["R20"],
                    Top1_star=best["Top1"],
                )
            else:
                # R=4 on both for cross-day when tgt has 4 reps; fit on all 4 of source? Spec: fit on source session, eval held-out
                # For s_a→s_b: fit on s_a all available train-ish reps {0,1,2} (and 3 if same pool), eval s_b R=4 mean
                fit_reps = [0, 1, 2]
                te_reps = [0, 1, 2, 3]
                res = eval_shift_pair(m, Y[m][sa], Y[m][sb], fit_reps, te_reps, F_shift, grid)
                rec = dict(
                    mouse=m,
                    src=sa,
                    tgt=sb,
                    dx_star=res["best"]["dx"],
                    dy_star=res["best"]["dy"],
                    FEV_00=res["at_00"]["FEV"],
                    FEV_star=res["best"]["FEV"],
                    delta_FEV=res["delta_FEV"],
                    R20_00=res["at_00"]["R20"],
                    R20_star=res["best"]["R20"],
                    delta_R20=res["delta_R20"],
                    Top1_star=res["best"]["Top1"],
                )
            pair_rows.append(rec)
            log(
                f"Pair {m} {sa}→{sb}: (dx*,dy*)=({rec['dx_star']},{rec['dy_star']}) "
                f"FEV00={rec['FEV_00']:.4f} FEVε={rec['FEV_star']:.4f} ΔFEV={rec['delta_FEV']:+.4f} "
                f"ΔR20={rec['delta_R20']:+.2f}"
            )

    # Row-perm + shuffled negctrl on one pair
    m0 = "mice1"
    Emp = Y[m0]["session1"][:, [0, 1, 2]].mean(1)
    Yte = Y[m0]["session4"][:, [0, 1, 2, 3]].mean(1)
    enc = fit_krr_dual(F0, Emp)
    mu = predict_krr(enc, F0)
    sig = fit_sigma_inv(Y[m0]["session1"][:, [0, 1, 2]])
    L = gaussian_ll(Yte, mu, sig["Sigma_inv"])
    perm = np.random.default_rng(0).permutation(2408)
    L_p = gaussian_ll(Yte[perm], mu, sig["Sigma_inv"])
    perm_err = float(np.max(np.abs(L_p - L[perm])))
    assert perm_err < 1e-4, perm_err
    # shuffled-glyph: permute predicted templates vs held-out neural (chance)
    perm_g = np.random.default_rng(128).permutation(2408)
    mu_ok = predict_krr(enc, F0)
    r2 = r_split(Y[m0]["session1"][:, [0, 1, 2]])
    active = r2 >= 0.05
    fev_shuf, _ = fev_wmean(mu_ok[perm_g], Yte, r2, active)
    assert fev_shuf <= 0.01, fev_shuf
    log(f"Gates: perm_err={perm_err:.2e} shuffled_FEV={fev_shuf:.4f} PASS")

    # Bonus session5 unlabeled (cached rates)
    s5_rows = []
    for m in MICE:
        p = root / f"test/task2/{m}/session5.npz"
        if not p.exists():
            print(f"MISSING: {p}")
            s5_rows.append(dict(mouse=m, status="MISSING", path=str(p)))
            continue
        rate_path = CACHE / f"s5_rates_{m}.npy"
        if rate_path.exists():
            rates = np.load(rate_path)
        else:
            z = np.load(p)
            n_units = int(z["unit_index"].max()) + 1
            n_g = len(z["sample_ids"])
            rates = np.zeros((n_g, n_units), np.float64)
            gp, tp, ss, ui = z["group_ptr"], z["trial_ptr"], z["spike_samples"], z["unit_index"]
            n_trials = 0
            for g in range(n_g):
                for t in range(int(gp[g]), int(gp[g + 1])):
                    a, b = int(tp[t]), int(tp[t + 1])
                    n_trials += 1
                    if b <= a:
                        continue
                    sm = ss[a:b]
                    un = ui[a:b]
                    msk = (sm >= 400) & (sm < 2500)
                    if np.any(msk):
                        np.add.at(rates[g], un[msk], 1.0)
            rates /= max(n_trials / max(n_g, 1), 1.0)
            np.save(rate_path, rates)
            log(f"S5 {m}: rates cached {rates.shape}")
        R_ids = rates[ids]
        R_ids = (R_ids - R_ids.mean(0)) / np.maximum(R_ids.std(0), 1e-3)
        Gn = unit_trace_gram(R_ids)
        tri = np.triu_indices(2408, 1)
        g_n = Gn[tri]
        Emp_tr = np.mean([Y[m][s][:, [0, 1, 2]].mean(1) for s in train_sessions], 0)
        enc = fit_krr_dual(F0, Emp_tr)
        best = None
        z0 = None
        for dx, dy in grid:
            F = F_shift[(dx, dy)]
            mu = predict_krr(enc, F)
            D = min(mu.shape[1], R_ids.shape[1])
            rsa = float(np.corrcoef(g_n, unit_trace_gram(mu[:, :D])[tri])[0, 1])
            q = (R_ids[:, :D] - R_ids[:, :D].mean(0)) / np.maximum(R_ids[:, :D].std(0), 1e-3)
            mu_d = (mu[:, :D] - mu[:, :D].mean(0)) / np.maximum(mu[:, :D].std(0), 1e-3)
            mean_max = float(np.mean((q @ mu_d.T).max(1)))
            row = dict(dx=dx, dy=dy, rsa_mu=rsa, mean_maxL=mean_max)
            if dx == 0 and dy == 0:
                z0 = row
            if best is None or row["rsa_mu"] > best["rsa_mu"]:
                best = row
        s5_rows.append(
            dict(
                mouse=m,
                status="OK",
                dx_star=best["dx"],
                dy_star=best["dy"],
                rsa_00=z0["rsa_mu"],
                rsa_star=best["rsa_mu"],
                delta_rsa=best["rsa_mu"] - z0["rsa_mu"],
                mean_maxL_00=z0["mean_maxL"],
                mean_maxL_star=best["mean_maxL"],
            )
        )
        log(
            f"S5 {m}: (dx*,dy*)=({best['dx']},{best['dy']}) rsa00={z0['rsa_mu']:.4f} "
            f"rsa*={best['rsa_mu']:.4f} Δ={best['rsa_mu']-z0['rsa_mu']:+.4f}"
        )

    # ═══════════════ Part 1B Micro-saccade ═══════════════
    log("Part 1B: micro-saccade marginalization (s1 rep3)")
    micro_grids = {
        "pm2": [(dx, dy) for dx in (-2, 0, 2) for dy in (-2, 0, 2)],
        "pm1": [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)],
    }
    # ensure features for ±1,±2
    for dx, dy in set(micro_grids["pm2"] + micro_grids["pm1"]):
        if (dx, dy) not in F_shift:
            F_shift[(dx, dy)] = glyph_features(shift_images(pix01, dx, dy).astype(np.float32))

    part1b = []
    for m in MICE:
        Emp = Y[m]["session1"][:, [0, 1, 2]].mean(1)
        Q = Y[m]["session1"][:, 3]
        enc = fit_krr_dual(F0, Emp)
        sig = fit_sigma_inv(Y[m]["session1"][:, [0, 1, 2]])
        for gname, gpts in micro_grids.items():
            L_stack = []
            for dx, dy in gpts:
                mu = predict_krr(enc, F_shift[(dx, dy)])
                L_stack.append(gaussian_ll(Q, mu, sig["Sigma_inv"]))
            L_stack = np.stack(L_stack, 0)  # (9, G, G) — wait LL is (N,G) with N=G
            # L_stack[d, i, g]
            L0 = L_stack[gpts.index((0, 0))]
            # uniform marg
            L_u = logsumexp(L_stack - np.log(len(gpts)), axis=0)
            # center-weighted
            pi = np.full(len(gpts), 0.0625)
            pi[gpts.index((0, 0))] = 0.5
            pi = pi / pi.sum()
            L_c = logsumexp(L_stack + np.log(pi)[:, None, None], axis=0)

            def pack(L, tag):
                t1, r20, r100 = rank_metrics(L)
                P = posterior(np.asarray(L, np.float32), 0.20)
                post_t1 = float((P.argmax(1) == np.arange(len(L))).mean() * 100)
                pred = (P @ util.T).argmax(1)
                uocf = float(util[pred, np.arange(len(L))].mean())
                return dict(tag=tag, preTop1=t1, preR20=r20, preR100=r100, postTop1=post_t1, utility_OCF=uocf)

            p0 = pack(L0, "delta00")
            pu = pack(L_u, "marg_uniform")
            pc = pack(L_c, "marg_center")
            # MAP shift fraction
            # per query: argmax_delta max_g L
            max_g = L_stack.max(-1)  # (D,N)
            map_d = max_g.argmax(0)
            nonzero = float((map_d != gpts.index((0, 0))).mean())
            # true-glyph rank vs MAP nonzero
            true_ll = np.stack([L_stack[d, np.arange(2408), np.arange(2408)] for d in range(len(gpts))])
            # rank of true under L0
            order0 = np.argsort(-L0, 1)
            rank0 = np.argmax(order0 == np.arange(2408)[:, None], 1)
            better = []
            for i in range(2408):
                d = int(map_d[i])
                if d == gpts.index((0, 0)):
                    continue
                # rank under MAP-delta LL
                Li = L_stack[d]
                oi = np.argsort(-Li[i])
                ri = int(np.argmax(oi == i))
                better.append(ri < rank0[i])
            frac_better = float(np.mean(better)) if better else float("nan")
            rec = dict(
                mouse=m,
                grid=gname,
                delta00=p0,
                marg_uniform=pu,
                marg_center=pc,
                frac_MAP_nonzero=nonzero,
                frac_MAP_nonzero_better_rank=frac_better,
                d_R20_u=pu["preR20"] - p0["preR20"],
                d_R20_c=pc["preR20"] - p0["preR20"],
                d_util_u=pu["utility_OCF"] - p0["utility_OCF"],
                d_util_c=pc["utility_OCF"] - p0["utility_OCF"],
            )
            part1b.append(rec)
            log(
                f"Micro {m}/{gname}: R20 00={p0['preR20']:.2f} margU={pu['preR20']:.2f} "
                f"margC={pc['preR20']:.2f} util00={p0['utility_OCF']:.3f} "
                f"MAP_nz={nonzero:.3f}"
            )

    # ═══════════════ Part 2 SF / Temporal retention ═══════════════
    log("Part 2: SF + temporal drift retention")
    bands = sf_bands(pix01)
    part2_sf = []
    part2_t = []
    for m in MICE:
        Y_same_tr = Y[m]["session1"][:, [0, 1]]
        Y_same_te = Y[m]["session1"][:, [2, 3]].mean(1)
        Emp_cross = np.mean([Y[m][s][:, [0, 1, 2]].mean(1) for s in train_sessions], 0)
        Y_cross_te = Y[m]["session4"][:, [0, 1, 2, 3]].mean(1)
        r2_same = r_split(Y_same_tr)
        r2_cross = r_split(Y[m]["session1"][:, [0, 1, 2]])
        act_s = r2_same >= 0.05
        act_c = r2_cross >= 0.05
        for bname, Fb in bands.items():
            # same-day LOGO: fit on Emp of reps01
            Emp_s = Y_same_tr.mean(1)
            pred_s = logo_predict(Fb, Emp_s)
            fev_s, _ = fev_wmean(pred_s, Y_same_te, r2_same, act_s)
            pred_c = logo_predict(Fb, Emp_cross)
            fev_c, _ = fev_wmean(pred_c, Y_cross_te, r2_cross, act_c)
            ret = fev_c / max(fev_s, 1e-8)
            part2_sf.append(dict(mouse=m, band=bname, FEV_same=fev_s, FEV_cross=fev_c, Retention=ret))

        # temporal bands from full Y9 (G,4,U,9) — map bins to ms
        # Y9 9 bins ≈ latency-aligned; approximate equal split of 40-250ms → ~23ms each
        # T0: bins 0-1, T1: 2-3, T2: 4-5, T3: 6-7, T4: 8
        raw = Y9full[m]["session1"]
        raw4 = Y9full[m]["session4"]
        t_slices = {
            "T0_0_40ms": slice(0, 2),
            "T1_40_80ms": slice(2, 4),
            "T2_80_130ms": slice(4, 6),
            "T3_130_190ms": slice(6, 8),
            "T4_190_250ms": slice(8, 9),
        }
        Fb = bands["SF4_Full_Rich"]
        for tname, sl in t_slices.items():
            # (G,R,U) for this temporal band
            Ys = raw[:, :, :, sl].mean(-1)
            Y4 = raw4[:, :, :, sl].mean(-1)
            Ys = zscore_fit(Ys, [0, 1, 2])
            Y4 = zscore_fit(Y4, [0, 1, 2])
            Emp_s = Ys[:, [0, 1]].mean(1)
            te_s = Ys[:, [2, 3]].mean(1)
            Emp_c = np.mean([zscore_fit(Y9full[m][s][:, :, :, sl].mean(-1), [0, 1, 2])[:, [0, 1, 2]].mean(1) for s in train_sessions], 0)
            te_c = Y4[:, [0, 1, 2, 3]].mean(1)
            r2s = r_split(Ys[:, [0, 1]])
            r2c = r_split(Ys[:, [0, 1, 2]])
            pred_s = logo_predict(Fb, Emp_s)
            pred_c = logo_predict(Fb, Emp_c)
            fev_s, _ = fev_wmean(pred_s, te_s, r2s, r2s >= 0.05)
            fev_c, _ = fev_wmean(pred_c, te_c, r2c, r2c >= 0.05)
            part2_t.append(
                dict(
                    mouse=m,
                    band=tname,
                    FEV_same=fev_s,
                    FEV_cross=fev_c,
                    Retention=fev_c / max(fev_s, 1e-8),
                )
            )

    # ═══════════════ Part 3 triggers ═══════════════
    gaze_live = False
    gaze_hits = []
    for r in pair_rows:
        if (r["dx_star"], r["dy_star"]) != (0, 0) and (
            r["delta_FEV"] >= 0.025 or r["delta_R20"] >= 2.5
        ):
            # same-day must be (0,0) — already asserted
            gaze_live = True
            gaze_hits.append(r)

    micro_live = False
    micro_hits = []
    for m in MICE:
        rows_m = [r for r in part1b if r["mouse"] == m and r["grid"] == "pm2"]
        if not rows_m:
            continue
        r = rows_m[0]
        # best of uniform/center
        ok_r20 = max(r["d_R20_u"], r["d_R20_c"]) >= 1.0
        ok_u = max(r["d_util_u"], r["d_util_c"]) >= 0.50
        micro_hits.append(dict(mouse=m, ok_r20=ok_r20, ok_util=ok_u, **{k: r[k] for k in ("d_R20_u", "d_R20_c", "d_util_u", "d_util_c")}))
    if all(h["ok_r20"] or h["ok_util"] for h in micro_hits) and len(micro_hits) == 2:
        # BOTH mice must beat
        if all((h["ok_r20"] or h["ok_util"]) for h in micro_hits):
            # stricter: each mouse must meet threshold
            micro_live = all(
                (h["d_R20_u"] >= 1.0 or h["d_R20_c"] >= 1.0 or h["d_util_u"] >= 0.5 or h["d_util_c"] >= 0.5)
                for h in micro_hits
            )

    drift_live = False
    # retention ratio vary ≥1.8x with FEV_cross≥0.15 in high-retention band
    for kind, rows in (("SF", part2_sf), ("T", part2_t)):
        for m in MICE:
            rs = [r for r in rows if r["mouse"] == m and r["FEV_cross"] >= 0.0]
            if not rs:
                continue
            rets = [r["Retention"] for r in rs]
            high = max(rs, key=lambda x: x["Retention"])
            low = min(rs, key=lambda x: x["Retention"])
            if high["Retention"] >= 1.8 * max(low["Retention"], 1e-8) and high["FEV_cross"] >= 0.15:
                drift_live = True

    if gaze_live:
        verdict = "GAZE_SHIFT_LIVE"
    elif micro_live:
        verdict = "MICROSACCADE_LIVE"
    elif drift_live:
        verdict = "DRIFT_BAND_WEIGHTING_LIVE"
    else:
        verdict = "ALL_PHYSICS_NULL"
    # multi-label style: list all that fire
    triggers = dict(
        GAZE_SHIFT_LIVE=gaze_live,
        MICROSACCADE_LIVE=micro_live,
        DRIFT_BAND_WEIGHTING_LIVE=drift_live,
        ALL_PHYSICS_NULL=(not gaze_live and not micro_live and not drift_live),
    )

    wall = time.time() - t0
    report = dict(
        experiment="EXP128_GAZE_SHIFT_AND_DRIFT_PHYSICS_AUDIT",
        ALLOW_KAGGLE_SUBMIT=False,
        gap_anchor=dict(live_LB=47.89296, rank1=59.61625),
        part0=dict(ledger=ledger, npz=npz_audit),
        part1a=dict(same_day=same_day, pairs=pair_rows, perm_err=perm_err, shuffled_FEV=fev_shuf, session5=s5_rows),
        part1b=part1b,
        part2=dict(spatial=part2_sf, temporal=part2_t),
        part3=dict(triggers=triggers, verdict=verdict, gaze_hits=gaze_hits, micro_hits=micro_hits),
        wall_s=wall,
    )
    (OUT / "REPORT_exp128.json").write_text(json.dumps(clean(report), indent=1))

    # ── print tables ──
    print("\n## Part 1A — Gaze Shift Pairs")
    print("| mouse | src→tgt | (dx*,dy*) | FEV00 | FEV* | ΔFEV | ΔR20 |")
    print("|---|---|---|---:|---:|---:|---:|")
    for r in pair_rows:
        print(
            f"| {r['mouse']} | {r['src']}→{r['tgt']} | ({r['dx_star']},{r['dy_star']}) | "
            f"{r['FEV_00']:.4f} | {r['FEV_star']:.4f} | {r['delta_FEV']:+.4f} | {r['delta_R20']:+.2f} |"
        )
    print(f"SameDayCtrl mice1/mice2 best=(0,0)/(0,0) PASS | perm_err={perm_err:.2e} shuf_FEV={fev_shuf:.4f}")
    print("\n### Session5 unlabeled")
    print("| mouse | (dx*,dy*) | rsa00 | rsa* | Δrsa |")
    print("|---|---|---:|---:|---:|")
    for r in s5_rows:
        if r.get("status") == "MISSING":
            print(f"| {r['mouse']} | MISSING | — | — | — |")
        else:
            print(
                f"| {r['mouse']} | ({r['dx_star']},{r['dy_star']}) | {r['rsa_00']:.4f} | "
                f"{r['rsa_star']:.4f} | {r['delta_rsa']:+.4f} |"
            )

    print("\n## Part 1B — Micro-saccade (pm2 grid)")
    print("| mouse | R20_00 | R20_margU | R20_margC | util_00 | util_U | util_C | MAP_nz |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in part1b:
        if r["grid"] != "pm2":
            continue
        print(
            f"| {r['mouse']} | {r['delta00']['preR20']:.2f} | {r['marg_uniform']['preR20']:.2f} | "
            f"{r['marg_center']['preR20']:.2f} | {r['delta00']['utility_OCF']:.3f} | "
            f"{r['marg_uniform']['utility_OCF']:.3f} | {r['marg_center']['utility_OCF']:.3f} | "
            f"{r['frac_MAP_nonzero']:.3f} |"
        )

    print("\n## Part 2 — SF Retention")
    print("| mouse | band | FEV_same | FEV_cross | Retention |")
    print("|---|---|---:|---:|---:|")
    for r in part2_sf:
        print(f"| {r['mouse']} | {r['band']} | {r['FEV_same']:.4f} | {r['FEV_cross']:.4f} | {r['Retention']:.3f} |")
    print("\n## Part 2 — Temporal Retention")
    print("| mouse | band | FEV_same | FEV_cross | Retention |")
    print("|---|---|---:|---:|---:|")
    for r in part2_t:
        print(f"| {r['mouse']} | {r['band']} | {r['FEV_same']:.4f} | {r['FEV_cross']:.4f} | {r['Retention']:.3f} |")

    print(f"\n## Part 3 — Verdict\ntriggers={triggers}\nverdict={verdict}")
    print(f"wall_s={wall:.2f}\nALLOW_KAGGLE_SUBMIT=False")
    print(f"Wrote {OUT / 'REPORT_exp128.json'}\nSTOP")


if __name__ == "__main__":
    main()
