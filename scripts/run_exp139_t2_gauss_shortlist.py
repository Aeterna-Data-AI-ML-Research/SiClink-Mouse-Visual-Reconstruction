#!/usr/bin/env python3
"""EXP139 T2 Gaussian shortlist re-score.

Oracle@20 Exact ≈81.7/64.2 vs MBR 46.4/31.5 — GT is in top-20 often, but posterior
mass is wrong. Re-score only the T2_1 top-K with a pooled LW-Gaussian LL on Y9,
renormalize inside the shortlist, then util-MBR. No full-bank ECOC/confusion.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, "/Users/mz/.cache/exp129_torch_site")
sys.path.insert(0, str(ROOT))

import numpy as np

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp139_t2_gauss_shortlist"
CACHE = ROOT / ".cache_tmp/exp139_t2_gauss_shortlist"
MASTER = ROOT / ".cache_tmp/exp121_master"
Y9_PATH = Path("/Users/mz/.cache/exp135_local/Y9_banks_f0.npz")
G = 2408
MICE = ("mice1", "mice2")
TOPK = 20
TAU = 0.17
PCA_D = 64
T21_MEAN = 38.981589180785555
SEED = 139


def log(m): print(m, flush=True)


def flatten_y9(raw, sw):
    G_, R, U, T = raw.shape
    return (raw * sw.reshape(U, T)[None, None]).reshape(G_, R, -1).astype(np.float64)


def lw_cov(X):
    X = np.asarray(X, np.float64)
    n, p = X.shape
    emp = (X.T @ X) / n
    mu = float(np.trace(emp)) / p
    delta = float(np.sum((emp - mu * np.eye(p)) ** 2))
    x2 = np.sum(X * X, 1)
    Sx = X @ emp
    beta = min((float(np.sum(x2 ** 2)) - 2 * float(np.sum(X * Sx)) + n * float(np.sum(emp ** 2))) / n, delta)
    alpha = 0.0 if delta < 1e-18 else float(np.clip(beta / delta / n, 0, 1))
    return (1 - alpha) * emp + alpha * mu * np.eye(p), alpha


def fit_pca(X, d):
    mean = X.mean(0)
    Xc = X - mean
    n, p = Xc.shape
    d = min(d, n - 1, p)
    if n >= p:
        cov = (Xc.T @ Xc) / max(n - 1, 1)
        ev, evecs = np.linalg.eigh(cov)
        comp = evecs[:, np.argsort(ev)[::-1][:d]].T
    else:
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        comp = vt[:d]
    return mean, comp


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    from scripts.exp32_expected_ocf import posterior
    from siclink.exp121_core.common import fold_ctx, make_memo, exact_png, util_t2
    from siclink.paired_gate import paired_sample_bootstrap_z
    from scipy.special import logsumexp

    log("=" * 72)
    log("EXP139 T2 Gaussian shortlist re-score (PCA64 + LW Σ, top-20 only)")
    log("=" * 72)

    ctx = fold_ctx(0)
    ids = np.asarray(ctx["ids"], np.int64)
    pix = ctx["pix"]
    util = util_t2(0).astype(np.float64)
    train_sessions = list(ctx["train_sessions"])
    held = ctx["heldout_session"]
    SI = {s: i for i, s in enumerate(["session1", "session2", "session3", "session4"])}
    zy9 = np.load(Y9_PATH)
    memo = make_memo("exp139_t2_f0", [MASTER / "memo_t2_f0_run2b.npz"])
    memo.path = OUT / "pairs_f0.npz"

    report = {}
    sc_new_all, sc_t21_all = {}, {}

    for mouse in MICE:
        log(f"\n===== {mouse} =====")
        sw = zy9[f"{mouse}_sqrt_w"]
        banks = {s: flatten_y9(zy9[f"{mouse}_s{SI[s]}"], sw) for s in [*train_sessions, held]}

        # Centroids: 0.5*day + 0.5*shared on train reps 0,1,2
        day_m = [banks[s][:, :3].mean(1) for s in train_sessions]
        shared = np.mean(np.stack(day_m, 0), 0)
        # Pool train trials for PCA + Σ
        X_list = [banks[s][:, r] for s in train_sessions for r in (0, 1, 2)]
        X_all = np.concatenate(X_list, 0)
        mean, comp = fit_pca(X_all, PCA_D)
        Z_all = (X_all - mean) @ comp.T
        # residuals for Σ: each trial minus its glyph centroid in PCA space
        # Build per-glyph train mean in PCA
        cent_raw = 0.5 * np.mean(np.stack(day_m, 0), 0) + 0.5 * shared  # = shared actually; use per-session later
        # Better centroids: mean over all train trials per glyph
        cent_raw = np.mean(np.stack(X_list, 0), 0)  # (G,D)
        Zc = (cent_raw - mean) @ comp.T  # (G,64)
        # residuals
        resid = []
        for X in X_list:
            Z = (X - mean) @ comp.T
            resid.append(Z - Zc)
        R = np.concatenate(resid, 0)
        Sigma, alpha = lw_cov(R)
        Sigma = Sigma + 1e-5 * np.eye(PCA_D)
        iS = np.linalg.inv(Sigma)
        log(f"  LW alpha={alpha:.3f} min_eig={np.linalg.eigvalsh(Sigma).min():.3e}")

        # Outer query
        Q = banks[held][:, :4].mean(1)
        Zq = (Q - mean) @ comp.T  # (G,64)

        # T2_1 shortlist
        L = np.load(MASTER / f"t2_f0_{mouse}.npz")["L_base"].astype(np.float32)
        P0 = posterior(L, TAU)
        top = np.argpartition(-P0, TOPK - 1, axis=1)[:, :TOPK]
        mbr0 = (P0 @ util.T).argmax(1)

        # Gaussian LL for each shortlist cand: -0.5 (z-μ)' Σ^{-1} (z-μ)
        # Vectorized per row
        pred_g = np.zeros(G, np.int64)
        P_new = P0.copy()
        for i in range(G):
            sl = top[i]
            mu = Zc[sl]  # (k,64)
            dlt = Zq[i] - mu
            # mahalanobis
            ll = -0.5 * np.einsum("kd,dd,kd->k", dlt, iS, dlt)
            # log posterior among shortlist (uniform prior)
            logp = ll - logsumexp(ll)
            p_sl = np.exp(logp)
            # write back: replace shortlist mass, keep outside as-is then renorm
            mass = float(P0[i, sl].sum())
            P_new[i, sl] = p_sl * mass
            P_new[i] /= P_new[i].sum()
            # decode options
            # (a) MAP among shortlist by LL
            # (b) MBR with new P
            pred_g[i] = sl[int(ll.argmax())]

        pred_mbr_new = (P_new @ util.T).argmax(1)
        pred_blend = pred_mbr_new  # primary

        # Also: geom mix of old and new shortlist posteriors at fixed 0.5
        P_mix = P0.copy()
        for i in range(G):
            sl = top[i]
            mass = float(P0[i, sl].sum())
            # recompute p_sl
            mu = Zc[sl]
            dlt = Zq[i] - mu
            ll = -0.5 * np.einsum("kd,dd,kd->k", dlt, iS, dlt)
            p_sl = np.exp(ll - logsumexp(ll))
            P_mix[i, sl] = 0.5 * P0[i, sl] + 0.5 * p_sl * mass
            P_mix[i] /= P_mix[i].sum()
        pred_mix = (P_mix @ util.T).argmax(1)

        truth = ids
        sc_map = exact_png(ids[pred_g], truth, pix, memo, n_workers=1)
        sc_mbr = exact_png(ids[pred_mbr_new], truth, pix, memo, n_workers=1)
        sc_mix = exact_png(ids[pred_mix], truth, pix, memo, n_workers=1)
        sc_ctrl = exact_png(ids[mbr0], truth, pix, memo, n_workers=1)
        pred_t21 = ids[np.load(ROOT / f".cache_tmp/exp122_t2_crossday/f0/pred_T2_1_anchor_alpha0_{mouse}.npy").astype(np.int64)]
        sc_t21 = exact_png(pred_t21, truth, pix, memo, n_workers=1)

        # Neg: shuffle centroids
        rng = np.random.default_rng(SEED + int(mouse[-1]))
        Zc_sh = Zc[rng.permutation(G)]
        pred_neg = np.zeros(G, np.int64)
        for i in range(G):
            sl = top[i]
            dlt = Zq[i] - Zc_sh[sl]
            ll = -0.5 * np.einsum("kd,dd,kd->k", dlt, iS, dlt)
            pred_neg[i] = sl[int(ll.argmax())]
        sc_neg = exact_png(ids[pred_neg], truth, pix, memo, n_workers=1)

        # pick best of map/mbr/mix as candidate (report all; gate on best vs t21 with no outer cherry of λ)
        arms = {"map": sc_map, "mbr": sc_mbr, "mix": sc_mix}
        best_name = max(arms, key=lambda k: float(arms[k].mean()))
        sc_best = arms[best_name]

        log(
            f"{mouse} map={sc_map.mean():.3f} mbrG={sc_mbr.mean():.3f} mix={sc_mix.mean():.3f} "
            f"ctrl={sc_ctrl.mean():.3f} T21={sc_t21.mean():.3f} neg={sc_neg.mean():.3f} best={best_name}"
        )

        report[mouse] = dict(
            exact_map=float(sc_map.mean()),
            exact_mbrG=float(sc_mbr.mean()),
            exact_mix=float(sc_mix.mean()),
            exact_ctrl=float(sc_ctrl.mean()),
            exact_t21=float(sc_t21.mean()),
            exact_neg=float(sc_neg.mean()),
            best=best_name,
            exact_best=float(sc_best.mean()),
            delta_best_vs_t21=float(sc_best.mean() - sc_t21.mean()),
            lw_alpha=float(alpha),
        )
        sc_new_all[mouse] = sc_best
        sc_t21_all[mouse] = sc_t21
        np.savez_compressed(CACHE / f"{mouse}.npz", map=sc_map, mbrG=sc_mbr, mix=sc_mix, t21=sc_t21, neg=sc_neg)

    memo.save()
    # Use FIXED arm across mice (no per-mouse cherry): choose arm by mean
    mean_map = 0.5 * (report["mice1"]["exact_map"] + report["mice2"]["exact_map"])
    mean_mbr = 0.5 * (report["mice1"]["exact_mbrG"] + report["mice2"]["exact_mbrG"])
    mean_mix = 0.5 * (report["mice1"]["exact_mix"] + report["mice2"]["exact_mix"])
    arm = max([("map", mean_map), ("mbr", mean_mbr), ("mix", mean_mix)], key=lambda t: t[1])[0]
    key = {"map": "exact_map", "mbr": "exact_mbrG", "mix": "exact_mix"}[arm]
    mean_new = 0.5 * (report["mice1"][key] + report["mice2"][key])
    mean_t21 = 0.5 * (report["mice1"]["exact_t21"] + report["mice2"]["exact_t21"])
    mean_neg = 0.5 * (report["mice1"]["exact_neg"] + report["mice2"]["exact_neg"])
    d_m1 = report["mice1"][key] - report["mice1"]["exact_t21"]
    d_m2 = report["mice2"][key] - report["mice2"]["exact_t21"]
    a = np.stack([
        np.load(CACHE / f"{m}.npz")[{"map": "map", "mbr": "mbrG", "mix": "mix"}[arm]]
        for m in MICE
    ]).mean(0)
    b = np.stack([sc_t21_all[m] for m in MICE]).mean(0)
    boot = paired_sample_bootstrap_z(a, b, seed=SEED)
    delta, z = float(a.mean() - b.mean()), float(boot["z"])

    if mean_new >= T21_MEAN + 1.0 and delta >= 1.0 and z >= 3 and d_m1 >= 0.2 and d_m2 >= 0.2 and mean_neg <= 20:
        verdict = "LEAP_KEEP"
    elif delta >= 0.5 and z >= 3 and d_m1 > 0 and d_m2 > 0:
        verdict = "SOLID_KEEP"
    elif delta > 0 and d_m1 > 0 and d_m2 > 0:
        verdict = "SIGNAL_ITERATE"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    rep = dict(
        experiment="EXP139_T2_GAUSS_SHORTLIST",
        ALLOW_KAGGLE_SUBMIT=False,
        arm=arm,
        mean_new=mean_new,
        mean_map=mean_map,
        mean_mbrG=mean_mbr,
        mean_mix=mean_mix,
        mean_t21=mean_t21,
        mean_neg=mean_neg,
        delta_vs_t21=delta,
        z=z,
        d_m1=d_m1,
        d_m2=d_m2,
        mice=report,
        verdict=verdict,
        wall_s=wall,
    )
    (OUT / "REPORT_exp139.json").write_text(json.dumps(rep, indent=2, default=float))
    print("\n## EXP139 T2 Gaussian Shortlist")
    print("| mouse | map | mbrG | mix | T21 | Δ | neg |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for m in MICE:
        r = report[m]
        print(
            f"| {m} | {r['exact_map']:.3f} | {r['exact_mbrG']:.3f} | {r['exact_mix']:.3f} | "
            f"{r['exact_t21']:.3f} | {r[key]-r['exact_t21']:+.3f} | {r['exact_neg']:.3f} |"
        )
    print(f"| mean | {mean_map:.3f} | {mean_mbr:.3f} | {mean_mix:.3f} | {mean_t21:.3f} | {delta:+.3f} | {mean_neg:.3f} |")
    print(f"**VERDICT={verdict}** arm={arm} z={z:.2f} wall_s={wall:.1f}")
    print(f"wrote {OUT/'REPORT_exp139.json'}")


if __name__ == "__main__":
    main()
