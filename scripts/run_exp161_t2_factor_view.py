"""EXP161 — T2 glyph-dependent factor variance in view space (Codex overnight).

Consult: .cache_tmp/overnight_2026-12-08_consult/answer.md

Fit 8 PCA axes on fit-day within-glyph Anscombe residuals (locked_q / fit from time_bank).
Per-glyph diagonal variance on those axes (pooled pseudo-df=16), ratio-clipped to [0.5,2] vs pool.
R[q,g] = Gaussian LL of query mean under glyph-g mean/var (var/n_rep).
Inject: L = L_ship + α * add_evidence(L_base, R, None), α∈{0,.25,.5,1}.
(Deviation disclosed: fusion-level inject overnight; view-branch rebuild if this passes.)

Advance: α*>0, mean inner ≥+0.10, each cell-mouse mean ≥−0.15.
Outer PASS: mean≥+0.30, mouse≥−0.15, z≥2.5.

Usage: FOLD=0 python scripts/run_exp161_t2_factor_view.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")

from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import build, fuse_t  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, load_train  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
G = 2408
N_AX = 8
PSEUDO_DF = 16
RATIO_CLIP = (0.5, 2.0)
ALPHAS = (0.0, 0.25, 0.5, 1.0)
INNER_ADVANCE = 0.10
PASS_MEAN, PASS_FLOOR, PASS_Z = 0.30, -0.15, 2.5
TAU_ANCHOR = 0.17
CACHE = ROOT / ".cache_tmp" / "exp122b_lda_fusion" / f"f{FOLD}"
_LOCK = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())["inner_lock"]
TAU_SHIP = float(_LOCK["tau_star"])
G1, G2 = float(_LOCK["gamma_star"]), float(_LOCK["gamma2_star"])
OUT = RUNS / "exp161_t2_factor_view" / f"f{FOLD}"
CONSULT = ROOT / ".cache_tmp" / "overnight_2026-12-08_consult" / "answer.md"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e161] {msg}", flush=True)


def decode(L, tau, U2):
    return (posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)


def anscombe_cube(X):
    """X (G,R,U,T) counts → (G,R,D) Anscombe flattened."""
    z = 2.0 * np.sqrt(X.astype(np.float64) + 0.375)
    return z.reshape(z.shape[0], z.shape[1], -1)


def factor_scores(fit_cubes, query_cube):
    """fit_cubes: list of (G,R,D); query (G,R,D) → R (G,G) factor LL."""
    n_rep_q = query_cube.shape[1]
    # within-glyph residuals for PCA
    res_list = []
    for cub in fit_cubes:
        mu = cub.mean(1)  # G,D
        res_list.append((cub - mu[:, None]).reshape(-1, cub.shape[-1]))
    Resid = np.concatenate(res_list, 0)
    Resid = Resid - Resid.mean(0)
    _, _, vt = np.linalg.svd(Resid, full_matrices=False)
    P = vt[:N_AX].T  # D,8
    # project means and residuals
    means = []
    proj_res = []
    for cub in fit_cubes:
        mu = cub.mean(1) @ P  # G,8
        means.append(mu)
        r = (cub - cub.mean(1, keepdims=True)) @ P  # G,R,8
        proj_res.append(r.reshape(-1, N_AX))
    mu_g = np.mean(np.stack(means, 0), 0)  # G,8
    # pooled var
    Rall = np.concatenate(proj_res, 0)
    v_pool = Rall.var(0) + 1e-8
    # per-glyph var with pseudo-df pool
    # gather per-glyph residuals across days
    per = [[] for _ in range(G)]
    for cub in fit_cubes:
        r = (cub - cub.mean(1, keepdims=True)) @ P  # G,R,8
        for g in range(G):
            per[g].append(r[g])
    v_g = np.zeros((G, N_AX))
    for g in range(G):
        rg = np.concatenate(per[g], 0)  # (n_rep_total, 8)
        n = rg.shape[0]
        raw = rg.var(0) + 1e-8
        # shrink toward pool with pseudo-df
        v = (n * raw + PSEUDO_DF * v_pool) / (n + PSEUDO_DF)
        ratio = np.clip(v / v_pool, *RATIO_CLIP)
        v_g[g] = ratio * v_pool
    # query mean projected
    xq = query_cube.mean(1) @ P  # G,8
    iv = n_rep_q / v_g  # G,8
    logdet = np.log(v_g / n_rep_q).sum(1)
    m2 = (mu_g ** 2 * iv).sum(1)
    mu_iv = mu_g * iv
    R = np.empty((G, G), np.float32)
    for q0 in range(0, G, 256):
        q1 = min(G, q0 + 256)
        x = xq[q0:q1]
        quad = (x ** 2) @ iv.T + m2[None, :] - 2.0 * (x @ mu_iv.T)
        R[q0:q1] = (-0.5 * (quad + logdet[None, :])).astype(np.float32)
    return R


def main():
    assert CONSULT.exists()
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    C = build()
    ids, pix, memo, U2 = C["ids"], C["pix"], C["memo"], C["U2"]
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    log(f"fold={FOLD} held={ctx['heldout_session']} tau={TAU_SHIP} g1={G1} g2={G2}")

    cubes = {m: [] for m in MICE}
    for m in MICE:
        for s in sessions:
            X, _ = load_train(m, s)
            cubes[m].append(anscombe_cube(X[ids]))

    for m in MICE:
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        mism = int((decode(Lship, TAU_SHIP, U2) != np.load(CACHE / f"pred_T2_1_boosted_lda_{m}.npy")).sum())
        mism_a = int((decode(C["LB"][m], TAU_ANCHOR, U2) != np.load(CACHE / f"pred_T2_1_anchor_alpha0_{m}.npy")).sum())
        log(f"preflight {m}: shipped {mism} anchor {mism_a}")
        assert mism == 0 and mism_a == 0

    cells = {}
    for m in MICE:
        for v in range(3):
            fit_idx = [a for a in range(3) if a != v]
            R = factor_scores([cubes[m][a] for a in fit_idx], cubes[m][v])
            Lship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            Lb = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            cells[(m, v)] = dict(Lship=Lship, Lb=Lb, R=R)
            log(f"inner {m} v{v}: factor R ready")

    base = {k: float(exact_png(ids[decode(c["Lship"], TAU_SHIP, U2)], ids, pix, memo).mean()) for k, c in cells.items()}

    def mean_gain(alpha):
        gains = []
        per_m = {m: [] for m in MICE}
        for (m, v), c in cells.items():
            L = c["Lship"] if alpha == 0 else c["Lship"] + alpha * add_evidence(c["Lb"], c["R"], None)
            s = float(exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo).mean())
            g = s - base[(m, v)]
            gains.append(g)
            per_m[m].append(g)
        return float(np.mean(gains)), {m: float(np.mean(per_m[m])) for m in MICE}

    inner = {}
    for a in ALPHAS:
        mg, pm = mean_gain(a)
        inner[a] = dict(mean=mg, per_mouse=pm)
        log(f"alpha={a}: mean {mg:+.4f} mice {pm}")

    alpha_star = max(ALPHAS, key=lambda a: (round(inner[a]["mean"], 9), -a))
    advance = bool(
        alpha_star > 0
        and inner[alpha_star]["mean"] >= INNER_ADVANCE
        and min(inner[alpha_star]["per_mouse"].values()) >= PASS_FLOOR
    )
    lock = {
        "fold": FOLD, "alpha_star": alpha_star, "inner": {str(a): inner[a] for a in ALPHAS},
        "advance": advance, "lock": {"tau": TAU_SHIP, "g1": G1, "g2": G2},
        "consult": str(CONSULT), "ALLOW_KAGGLE_SUBMIT": False,
        "deviation": "factor LLR fused at L_ship (not re-built into hooked_view)",
    }
    (OUT / "SELECTION_LOCK.json").write_text(json.dumps(lock, indent=2, default=float))
    report = dict(lock)
    if not advance:
        report["verdict"] = "KILL_INNER_NO_ADVANCE"
        report["wall_s"] = time.time() - t0
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        log(f"stop alpha*={alpha_star} mean={inner[alpha_star]['mean']:+.4f}")
        return report

    per, sel_s, ship_s = {}, [], []
    for m in MICE:
        R = factor_scores([cubes[m][a] for a in range(3)], cubes[m][3])
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        L = Lship + alpha_star * add_evidence(C["LB"][m].astype(np.float32), R, None)
        s_ship = exact_png(ids[decode(Lship, TAU_SHIP, U2)], ids, pix, memo)
        s_sel = exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo)
        per[m] = dict(ocf_ship=float(s_ship.mean()), ocf_sel=float(s_sel.mean()), gain=float((s_sel - s_ship).mean()))
        sel_s.append(np.asarray(s_sel, np.float64))
        ship_s.append(np.asarray(s_ship, np.float64))
        log(f"outer {m}: {per[m]}")
    gains = [per[m]["gain"] for m in MICE]
    mean_gain_o = float(np.mean(gains))
    zstat = paired_sample_bootstrap_z(np.concatenate(sel_s), np.concatenate(ship_s))
    passed = bool(mean_gain_o >= PASS_MEAN and min(gains) >= PASS_FLOOR and zstat["z"] >= PASS_Z)
    report.update(outer=dict(alpha=alpha_star, per_mouse=per, mean_gain=mean_gain_o, paired_bootstrap=zstat),
                  verdict="PASS_TO_FOLD1" if passed else "KILL_OUTER", wall_s=time.time() - t0)
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(json.dumps({"verdict": report["verdict"], "mean_gain": mean_gain_o, "z": zstat["z"]}, default=float))
    return report


if __name__ == "__main__":
    main()
