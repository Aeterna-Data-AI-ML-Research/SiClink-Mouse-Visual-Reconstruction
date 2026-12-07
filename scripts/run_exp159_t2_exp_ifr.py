"""EXP159 — T2 explicit IFR exponential-kernel features (Codex RUN_B, fold 0).

Consult: .cache_tmp/exp159_consult/answer.md

Recipe (locked):
  - Causal exp kernel, 8 ms decay, unit area, on raw 30 kHz spike timestamps.
  - Integrate into 10×25 ms windows over 0–250 ms.
  - Per repeat: Anscombe 2√(mass+⅜); mean over 4 reps → (G, 10U) features.
  - Control: same kernel, but each spike’s start time averaged uniformly over its
    original 10 ms bin (300 samples) — preserves bin counts, removes sub-bin timing.
  - Identifier: EXP155 whitened shrinkage Gaussian.
  - Fuse: L_ship + α * add_evidence(L_base, R, None), α ∈ {0, 0.05, 0.10, 0.20}.
  - Fold-0 locks τ=0.24, γ1=0.35, γ2=0.5. Inner LODO 6 cells. Ties → smaller α.
  - Advance only if α*>0 AND gain≥+0.10 vs shipped AND ≥+0.05 vs control@α*.
  - Outer once: PASS mean≥+0.30, each mouse≥−0.15, paired z≥2.5.

Usage: FOLD=0 python scripts/run_exp159_t2_exp_ifr.py
       FOLD=0 python scripts/run_exp159_t2_exp_ifr.py --smoke
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")

from scripts.exp32_expected_ocf import posterior  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import build, fuse_t  # noqa: E402
from scripts.run_exp155_t2_whitened_gauss import whitened_gauss_scores  # noqa: E402
from siclink.exp121_core.common import (  # noqa: E402
    MASTER, MICE, RUNS, _catalog, exact_png, fold_ctx, load_train,
)
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

FOLD = int(os.environ.get("FOLD", "0"))
G = 2408
TAU_ANCHOR = 0.17
ALPHAS = (0.0, 0.05, 0.10, 0.20)
INNER_VS_SHIP = 0.10
INNER_VS_CTRL = 0.05
PASS_MEAN, PASS_FLOOR, PASS_Z = 0.30, -0.15, 2.5
SR = 30_000.0
TAU_MS = 8.0
TAU_SAMP = TAU_MS * SR / 1000.0  # 240
WIN_MS = 25.0
WIN_SAMP = int(WIN_MS * SR / 1000.0)  # 750
N_WIN = 10
BIN10 = 300
CACHE = ROOT / ".cache_tmp" / "exp122b_lda_fusion" / f"f{FOLD}"
_LOCK = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())["inner_lock"]
TAU_SHIP = float(_LOCK["tau_star"])
G1 = float(_LOCK["gamma_star"])
G2 = float(_LOCK["gamma2_star"])
OUT = RUNS / "exp159_t2_exp_ifr" / f"f{FOLD}"
CONSULT = ROOT / ".cache_tmp" / "exp159_consult" / "answer.md"
FEAT_CACHE = MASTER / f"exp159_ifr_f{FOLD}"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e159] {msg}", flush=True)


def decode(L, tau, U2):
    return (posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)


def _sum_exp(s0: int, s1: int) -> float:
    if s1 < s0:
        return 0.0
    r = np.exp(1.0 / TAU_SAMP)
    return float(np.exp(s0 / TAU_SAMP) * (1.0 - r ** (s1 - s0 + 1)) / (1.0 - r))


def _avg_bin_window(L: int, a: int, b: int, width: int = BIN10) -> float:
    """Mean kernel mass in [a,b) when spike start ~ Uniform{L..L+width-1}."""
    R = L + width - 1
    total = 0.0
    lo, hi = L, min(R, a)
    if hi >= lo:
        c = np.exp(-a / TAU_SAMP) - np.exp(-b / TAU_SAMP)
        total += c * _sum_exp(lo, hi)
    lo, hi = max(L, a + 1), min(R, b - 1)
    if hi >= lo:
        total += (hi - lo + 1) - np.exp(-b / TAU_SAMP) * _sum_exp(lo, hi)
    return total / width


# Precompute control table: bin × window → mass (25 bins × 10 windows).
_CTRL_TAB = None


def ctrl_table():
    global _CTRL_TAB
    if _CTRL_TAB is None:
        tab = np.zeros((25, N_WIN), np.float64)
        for bi in range(25):
            L = bi * BIN10
            for w in range(N_WIN):
                a, b = w * WIN_SAMP, (w + 1) * WIN_SAMP
                tab[bi, w] = _avg_bin_window(L, a, b)
        _CTRL_TAB = tab
    return _CTRL_TAB


def window_mass_exact(ss: np.ndarray) -> np.ndarray:
    """ss (N,) sample times → (N, N_WIN) exact causal-exp window masses."""
    s = ss.astype(np.float64)[:, None]
    a = (np.arange(N_WIN) * WIN_SAMP)[None, :].astype(np.float64)
    b = a + WIN_SAMP
    m1 = s <= a
    m2 = (s > a) & (s < b)
    out = np.where(m1, np.exp(-(a - s) / TAU_SAMP) - np.exp(-(b - s) / TAU_SAMP), 0.0)
    out = np.where(m2, 1.0 - np.exp(-(b - s) / TAU_SAMP), out)
    return out


def extract_session_features(mouse: str, session: str, ids: np.ndarray):
    """Return feat_exact (G,10U), feat_ctrl (G,10U), and assert count recovery."""
    FEAT_CACHE.mkdir(parents=True, exist_ok=True)
    tag = f"{mouse}_{session}"
    p_ex = FEAT_CACHE / f"{tag}_exact.npy"
    p_ct = FEAT_CACHE / f"{tag}_ctrl.npy"
    if p_ex.exists() and p_ct.exists():
        return np.load(p_ex), np.load(p_ct)

    root, blocks = _catalog()
    e = next(b for b in blocks if b["split"] == "train" and (b["mouse"], b["session"]) == (mouse, session))
    U = int(e["n_units"])
    d = np.load(root / e["path"], allow_pickle=True)
    tp = d["trial_ptr"]
    nT = len(tp) - 1
    tr = np.repeat(np.arange(nT), np.diff(tp))
    ss = d["spike_samples"].astype(np.int64)
    ui = d["unit_index"].astype(np.int64)
    assert int(ss.max()) < 7500 and int(ui.max()) < U

    # Count recovery vs load_train bins.
    X_bin = np.bincount((tr * U + ui) * 25 + ss // BIN10, minlength=nT * U * 25).reshape(nT, U, 25)
    X_ref, _B = load_train(mouse, session)
    order = np.lexsort((np.asarray(d["sample_ids"]).astype(str), np.asarray(d["target"], np.int64)))
    y = np.asarray(d["target"], np.int64)[order].reshape(2748, 4)
    assert (y == np.arange(2748)[:, None]).all()
    X_ord = X_bin[order].reshape(2748, 4, U, 25)
    assert np.array_equal(X_ord, X_ref), f"count recovery failed {mouse} {session}"

    # Exact IFR masses (nT, U, N_WIN)
    masses = window_mass_exact(ss)
    M_ex = np.zeros((nT, U, N_WIN), np.float64)
    np.add.at(M_ex, (tr, ui), masses)

    # Control from bin table
    tab = ctrl_table()
    bins = ss // BIN10
    M_ct = np.zeros((nT, U, N_WIN), np.float64)
    np.add.at(M_ct, (tr, ui), tab[bins])

    def pack(M):
        M = M[order].reshape(2748, 4, U, N_WIN)
        A = 2.0 * np.sqrt(M + 0.375)
        feat = A.mean(1)  # (2748, U, 10)
        feat = feat.transpose(0, 2, 1).reshape(2748, N_WIN * U).astype(np.float32)
        return feat[ids]

    fe, fc = pack(M_ex), pack(M_ct)
    assert fe.shape == (G, N_WIN * U) and fc.shape == (G, N_WIN * U)
    np.save(p_ex, fe)
    np.save(p_ct, fc)
    log(f"features {mouse} {session}: exact/ctrl {fe.shape}")
    return fe, fc


def smoke():
    """Demo-data extraction smoke + official mice1 session1 count-recovery assert."""
    from siclink.paths import load_paths
    demo = load_paths().demo if hasattr(load_paths(), "demo") else ROOT / "data" / "demo_dataset"
    log(f"smoke: demo root {demo} exists={demo.exists()}")
    ctx = fold_ctx(0)
    ids = ctx["ids"]
    # Official recovery on one session (Codex assert).
    fe, fc = extract_session_features("mice1", "session1", ids)
    assert fe.shape[0] == G and fc.shape[0] == G
    assert np.isfinite(fe).all() and np.isfinite(fc).all()
    # Exact should differ from control (sub-bin timing).
    diff = float(np.mean(np.abs(fe - fc)))
    log(f"smoke: mean |exact-ctrl|={diff:.6f} (expect >0)")
    assert diff > 0
    log("smoke PASS")
    return True


def main():
    assert CONSULT.exists(), "missing Codex consult"
    assert FOLD == 0, "EXP159 locked to fold 0 first"
    assert abs(TAU_SHIP - 0.24) < 1e-9 and abs(G1 - 0.35) < 1e-9 and abs(G2 - 0.5) < 1e-9
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    C = build()
    ids, pix, memo, U2 = C["ids"], C["pix"], C["memo"], C["U2"]
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    log(f"fold={FOLD} held={ctx['heldout_session']} lock tau={TAU_SHIP} g1={G1} g2={G2}")
    log(f"consult={CONSULT}")

    # Features per mouse × day
    Fex, Fct = {m: [] for m in MICE}, {m: [] for m in MICE}
    for m in MICE:
        for s in sessions:
            fe, fc = extract_session_features(m, s, ids)
            Fex[m].append(fe)
            Fct[m].append(fc)

    # Preflight
    for m in MICE:
        Lship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        ref = np.load(CACHE / f"pred_T2_1_boosted_lda_{m}.npy")
        ref_a = np.load(CACHE / f"pred_T2_1_anchor_alpha0_{m}.npy")
        mism = int((decode(Lship, TAU_SHIP, U2) != ref).sum())
        mism_a = int((decode(C["LB"][m], TAU_ANCHOR, U2) != ref_a).sum())
        log(f"preflight {m}: shipped {mism}, anchor {mism_a}")
        assert mism == 0 and mism_a == 0

    # Inner cells
    cells = {}
    for m in MICE:
        for v in range(3):
            fit = [a for a in range(3) if a != v]
            Rex = whitened_gauss_scores([Fex[m][a] for a in fit], Fex[m][v])
            Rct = whitened_gauss_scores([Fct[m][a] for a in fit], Fct[m][v])
            Lship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            Lb = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            cells[(m, v)] = dict(Lship=Lship, Lb=Lb, Rex=Rex, Rct=Rct)
            log(f"inner {m} v{v}: identifiers ready")

    base = {
        k: float(exact_png(ids[decode(c["Lship"], TAU_SHIP, U2)], ids, pix, memo).mean())
        for k, c in cells.items()
    }

    def mean_gain(which: str, alpha: float) -> float:
        gains = []
        for key, c in cells.items():
            if alpha == 0.0:
                L = c["Lship"]
            else:
                R = c["Rex"] if which == "exact" else c["Rct"]
                L = c["Lship"] + alpha * add_evidence(c["Lb"], R, None)
            s = float(exact_png(ids[decode(L, TAU_SHIP, U2)], ids, pix, memo).mean())
            gains.append(s - base[key])
        return float(np.mean(gains))

    inner_exact = {a: mean_gain("exact", a) for a in ALPHAS}
    inner_ctrl = {a: mean_gain("ctrl", a) for a in ALPHAS}
    for a in ALPHAS:
        log(f"alpha={a}: exact {inner_exact[a]:+.4f}  ctrl {inner_ctrl[a]:+.4f}")

    # Select α on exact arm; ties → smaller α. α=0 is shipped.
    alpha_star = max(ALPHAS, key=lambda a: (round(inner_exact[a], 9), -a))
    lock = {
        "fold": FOLD,
        "heldout": ctx["heldout_session"],
        "alpha_star": alpha_star,
        "inner_exact": {str(a): inner_exact[a] for a in ALPHAS},
        "inner_ctrl": {str(a): inner_ctrl[a] for a in ALPHAS},
        "lock": {"tau": TAU_SHIP, "g1": G1, "g2": G2},
        "consult": str(CONSULT),
        "ALLOW_KAGGLE_SUBMIT": False,
        "kernel": {"tau_ms": TAU_MS, "win_ms": WIN_MS, "n_win": N_WIN},
    }
    (OUT / "SELECTION_LOCK.json").write_text(json.dumps(lock, indent=2, default=float))

    gain_ship = inner_exact[alpha_star]
    gain_vs_ctrl = inner_exact[alpha_star] - inner_ctrl[alpha_star]
    advance = bool(
        alpha_star > 0.0
        and gain_ship >= INNER_VS_SHIP
        and gain_vs_ctrl >= INNER_VS_CTRL
    )
    report = dict(lock)
    report.update(gain_vs_ship=gain_ship, gain_vs_ctrl=gain_vs_ctrl, advance=advance)
    if not advance:
        report["verdict"] = "KILL_INNER_NO_ADVANCE"
        report["wall_s"] = time.time() - t0
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        log(f"stop before outer: alpha*={alpha_star} gain_ship={gain_ship:+.4f} vs_ctrl={gain_vs_ctrl:+.4f}")
        return report

    # Outer
    per, sel_s, ship_s = {}, [], []
    for m in MICE:
        Rex = whitened_gauss_scores([Fex[m][a] for a in range(3)], Fex[m][3])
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
        smoke()
    else:
        main()
