"""EXP160 — T2 ON/OFF ink-channel split (Codex-locked, fold 0).

Consult: .cache_tmp/exp160_consult/answer.md

Visual channels (64×64 binary B=1[PNG≥128]):
  D = G_σ1*B − G_σ3*B (Gaussian blur σ in pixels, zero-pad, 4σ truncate)
  ON=max(D,0), OFF=max(−D,0); pool 4×4 → P
  Split features: [P|D|, P D] / √2  (dim 512)
  Control: P|D| / √2 only (dim 256)

Neural y: windows (3,7),(7,11),(11,16),(16,23) on 10 ms bins; √(c+⅜); mean over 4 reps.

Ridge: fit-day stacked y ~ visual X, λ=||F_ctrl||_F²/256 (shared).
R_qg = −½ Σ_j (y_qj − ŷ_gj)² / v_j with shared v (ctrl residual var, 10% shrink).

Fuse: L_ship + α * add_evidence(L_base, R, None), α∈{0,0.05,0.10,0.20}.
Advance: α*>0, gain≥+0.10 vs shipped, and ≥+0.05 vs control@α*.
Outer PASS: mean≥+0.30, mouse≥−0.15, z≥2.5.

Usage: FOLD=0 python scripts/run_exp160_t2_onoff_ink.py [--smoke]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")

from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import build, fuse_t  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, load_train  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
G = 2408
TAU_ANCHOR = 0.17
ALPHAS = (0.0, 0.05, 0.10, 0.20)
WINDOWS = ((3, 7), (7, 11), (11, 16), (16, 23))
INNER_VS_SHIP, INNER_VS_CTRL = 0.10, 0.05
PASS_MEAN, PASS_FLOOR, PASS_Z = 0.30, -0.15, 2.5
SHRINK = 0.1
CACHE = ROOT / ".cache_tmp" / "exp122b_lda_fusion" / f"f{FOLD}"
_LOCK = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())["inner_lock"]
TAU_SHIP, G1, G2 = float(_LOCK["tau_star"]), float(_LOCK["gamma_star"]), float(_LOCK["gamma2_star"])
OUT = RUNS / "exp160_t2_onoff_ink" / f"f{FOLD}"
CONSULT = ROOT / ".cache_tmp" / "exp160_consult" / "answer.md"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e160] {msg}", flush=True)


def decode(L, tau, U2):
    return (posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)


def dog_maps(bin64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """bin64 (G,64,64) float {0,1} → pooled |D| and signed D, each (G,16,16)."""
    # truncate ~4σ: scipy gaussian_filter uses infinite support approx; truncate=4
    g1 = gaussian_filter(bin64, sigma=(0, 1.0, 1.0), mode="constant", cval=0.0, truncate=4.0)
    g3 = gaussian_filter(bin64, sigma=(0, 3.0, 3.0), mode="constant", cval=0.0, truncate=4.0)
    D = g1 - g3
    absD = np.abs(D)
    # 4×4 pool
    abs_p = absD.reshape(G, 16, 4, 16, 4).mean((2, 4))
    signed_p = D.reshape(G, 16, 4, 16, 4).mean((2, 4))
    return abs_p.astype(np.float64), signed_p.astype(np.float64)


def visual_features(pix_ids: np.ndarray):
    B = (pix_ids >= 128).astype(np.float64)
    abs_p, signed_p = dog_maps(B)
    inv = 1.0 / np.sqrt(2.0)
    F_split = np.concatenate([abs_p.reshape(G, -1) * inv, signed_p.reshape(G, -1) * inv], 1)
    F_ctrl = abs_p.reshape(G, -1) * inv
    # center columns
    F_split = F_split - F_split.mean(0, keepdims=True)
    F_ctrl = F_ctrl - F_ctrl.mean(0, keepdims=True)
    return F_split.astype(np.float64), F_ctrl.astype(np.float64)


def neural_day(X_ids: np.ndarray) -> np.ndarray:
    """X (G,4,U,25) counts → (G, 4U) Anscombe window means."""
    counts = np.stack([X_ids[..., a:b].sum(-1) for a, b in WINDOWS], -1)  # G,4,U,4
    A = np.sqrt(counts.astype(np.float64) + 0.375)
    return A.mean(1).reshape(G, -1)  # G, U*4


def ridge_templates(X_vis: np.ndarray, Y_days: list[np.ndarray], lam: float):
    """X_vis (G,Fv), Y_days list of (G,Fy) → W (Fv,Fy), Ŷ (G,Fy), resid var (Fy,)."""
    Y = np.concatenate(Y_days, 0)  # A*G, Fy
    X = np.tile(X_vis, (len(Y_days), 1))
    XtX = X.T @ X
    XtX.flat[:: XtX.shape[0] + 1] += lam
    W = np.linalg.solve(XtX, X.T @ Y)
    Yhat = X_vis @ W
    # residuals on stacked fit rows vs tiled predictions
    resid = Y - np.tile(Yhat, (len(Y_days), 1))
    var = resid.var(0) + 1e-6
    var = (1.0 - SHRINK) * var + SHRINK * float(var.mean())
    return W, Yhat, var.astype(np.float64)


def score_R(Yq: np.ndarray, Yhat: np.ndarray, var: np.ndarray) -> np.ndarray:
    """(G,Fy) query × (G,Fy) templates → (G,G) LL."""
    iv = 1.0 / var
    # -0.5 * (||y||^2_iv + ||mu||^2_iv - 2 y·(mu*iv))
    z2 = (Yq * Yq) @ iv
    m2 = (Yhat * Yhat) @ iv
    cross = Yq @ (Yhat * iv[None, :]).T
    return (-0.5 * (z2[:, None] + m2[None, :] - 2.0 * cross)).astype(np.float32)


def smoke(pix, ids):
    Fs, Fc = visual_features(pix[ids])
    assert Fs.shape == (G, 512) and Fc.shape == (G, 256)
    X, _ = load_train("mice1", "session1")
    y = neural_day(X[ids])
    assert y.shape[0] == G and y.shape[1] % 4 == 0
    lam = float(np.linalg.norm(Fc, "fro") ** 2 / 256.0)
    W, Yhat, var = ridge_templates(Fs, [y], lam)
    R = score_R(y, Yhat, var)
    assert R.shape == (G, G) and np.isfinite(R).all()
    log(f"smoke: F_split {Fs.shape} F_ctrl {Fc.shape} lam={lam:.4g} R finite OK")
    return True


def main():
    assert CONSULT.exists()
    assert FOLD == 0
    assert abs(TAU_SHIP - 0.24) < 1e-9 and abs(G1 - 0.35) < 1e-9 and abs(G2 - 0.5) < 1e-9
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    C = build()
    ids, pix, memo, U2 = C["ids"], C["pix"], C["memo"], C["U2"]
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    log(f"fold={FOLD} held={ctx['heldout_session']} lock tau={TAU_SHIP} g1={G1} g2={G2}")

    F_split, F_ctrl = visual_features(pix[ids])
    lam = float(np.linalg.norm(F_ctrl, "fro") ** 2 / 256.0)
    log(f"visual split {F_split.shape} ctrl {F_ctrl.shape} lam={lam:.6g}")

    Y = {m: [] for m in MICE}
    for m in MICE:
        for s in sessions:
            X, _B = load_train(m, s)
            Y[m].append(neural_day(X[ids]))

    for m in MICE:
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        mism = int((decode(Lship, TAU_SHIP, U2) != np.load(CACHE / f"pred_T2_1_boosted_lda_{m}.npy")).sum())
        mism_a = int((decode(C["LB"][m], TAU_ANCHOR, U2) != np.load(CACHE / f"pred_T2_1_anchor_alpha0_{m}.npy")).sum())
        log(f"preflight {m}: shipped {mism} anchor {mism_a}")
        assert mism == 0 and mism_a == 0

    cells = {}
    for m in MICE:
        for v in range(3):
            fit = [a for a in range(3) if a != v]
            Yfit = [Y[m][a] for a in fit]
            # shared v from control residuals
            _Wc, _Yc, var = ridge_templates(F_ctrl, Yfit, lam)
            Ws, Yhats, _ = ridge_templates(F_split, Yfit, lam)
            Wc, Yhatc, _ = ridge_templates(F_ctrl, Yfit, lam)
            Yq = Y[m][v]
            Rs = score_R(Yq, Yhats, var)
            Rc = score_R(Yq, Yhatc, var)
            Lship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            Lb = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            cells[(m, v)] = dict(Lship=Lship, Lb=Lb, Rs=Rs, Rc=Rc)
            log(f"inner {m} v{v}: ready")

    base = {
        k: float(exact_png(ids[decode(c["Lship"], TAU_SHIP, U2)], ids, pix, memo).mean())
        for k, c in cells.items()
    }

    def mean_gain(arm: str, alpha: float) -> float:
        gains = []
        for key, c in cells.items():
            if alpha == 0.0:
                L = c["Lship"]
            else:
                R = c["Rs"] if arm == "split" else c["Rc"]
                L = c["Lship"] + alpha * add_evidence(c["Lb"], R, None)
            s = float(exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo).mean())
            gains.append(s - base[key])
        return float(np.mean(gains))

    inner_s = {a: mean_gain("split", a) for a in ALPHAS}
    inner_c = {a: mean_gain("ctrl", a) for a in ALPHAS}
    for a in ALPHAS:
        log(f"alpha={a}: split {inner_s[a]:+.4f}  ctrl {inner_c[a]:+.4f}")

    alpha_star = max(ALPHAS, key=lambda a: (round(inner_s[a], 9), -a))
    gain_ship = inner_s[alpha_star]
    gain_vs_ctrl = inner_s[alpha_star] - inner_c[alpha_star]
    advance = bool(alpha_star > 0.0 and gain_ship >= INNER_VS_SHIP and gain_vs_ctrl >= INNER_VS_CTRL)

    lock = {
        "fold": FOLD,
        "heldout": ctx["heldout_session"],
        "alpha_star": alpha_star,
        "inner_split": {str(a): inner_s[a] for a in ALPHAS},
        "inner_ctrl": {str(a): inner_c[a] for a in ALPHAS},
        "gain_vs_ship": gain_ship,
        "gain_vs_ctrl": gain_vs_ctrl,
        "lam": lam,
        "lock": {"tau": TAU_SHIP, "g1": G1, "g2": G2},
        "consult": str(CONSULT),
        "ALLOW_KAGGLE_SUBMIT": False,
    }
    (OUT / "SELECTION_LOCK.json").write_text(json.dumps(lock, indent=2, default=float))
    report = dict(lock)
    report["advance"] = advance
    if not advance:
        report["verdict"] = "KILL_INNER_NO_ADVANCE"
        report["wall_s"] = time.time() - t0
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        log(f"stop: alpha*={alpha_star} gain_ship={gain_ship:+.4f} vs_ctrl={gain_vs_ctrl:+.4f}")
        return report

    per, sel_s, ship_s = {}, [], []
    for m in MICE:
        Yfit = [Y[m][a] for a in range(3)]
        _Wc, _Yc, var = ridge_templates(F_ctrl, Yfit, lam)
        Ws, Yhats, _ = ridge_templates(F_split, Yfit, lam)
        Rex = score_R(Y[m][3], Yhats, var)
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        L = Lship + alpha_star * add_evidence(C["LB"][m].astype(np.float32), Rex, None)
        s_ship = exact_png(ids[decode(Lship, TAU_SHIP, U2)], ids, pix, memo)
        s_sel = exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo)
        per[m] = dict(ocf_ship=float(s_ship.mean()), ocf_sel=float(s_sel.mean()), gain=float((s_sel - s_ship).mean()))
        sel_s.append(np.asarray(s_sel, np.float64))
        ship_s.append(np.asarray(s_ship, np.float64))
        log(f"outer {m}: shipped {s_ship.mean():.4f} selected {s_sel.mean():.4f} gain {per[m]['gain']:+.4f}")

    gains = [per[m]["gain"] for m in MICE]
    mean_gain_o = float(np.mean(gains))
    zstat = paired_sample_bootstrap_z(np.concatenate(sel_s), np.concatenate(ship_s))
    passed = bool(mean_gain_o >= PASS_MEAN and min(gains) >= PASS_FLOOR and zstat["z"] >= PASS_Z)
    report.update(
        outer=dict(alpha=alpha_star, per_mouse=per, mean_gain=mean_gain_o, paired_bootstrap=zstat),
        verdict="PASS_TO_FOLD1" if passed else "KILL_OUTER",
        wall_s=time.time() - t0,
    )
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(json.dumps({"verdict": report["verdict"], "alpha": alpha_star, "mean_gain": mean_gain_o, "z": zstat["z"]}, default=float))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        ctx = fold_ctx(0)
        smoke(ctx["pix"], ctx["ids"])
    else:
        main()
