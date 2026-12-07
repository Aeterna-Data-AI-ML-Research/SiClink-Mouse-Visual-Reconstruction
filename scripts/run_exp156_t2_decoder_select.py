"""EXP156 — T2 selection stage: tau x top-K restricted expected-utility decoding, fold 0.

Motivation: T2 fold-0 oracle@20 is about 73 vs MBR about 39, so the decoder (not the likelihood)
is a candidate lever. This stage does NOT change the likelihood. It changes only how the shipped
posterior P = posterior(L, tau) is decoded:
  mode "all" (shipped): pred = argmax_c sum_g P[q,g] U[c,g]  (MBR over all glyphs)
  mode K (restricted):  support S_q = top-K of P[q]; renormalise P on S_q; candidates restricted to S_q;
                        pred = argmax_{c in S_q} sum_{g in S_q} P~[q,g] U[c,g].
Shipped reference: tau 0.24, mode all.

Protocol (locked, same as EXP152): INNER only selects (tau, mode) over six mouse-day cells using the
shipped fused L (L = fuse_t(LIN, ZIN, ZLIN, G1, G2)). Mean paired exact PNG gain vs the shipped decode.
Ties -> shipped. Outer (one read, only if the selected setting differs from shipped): preflights
(shipped decode reproduces pred_T2_1_boosted_lda and anchor predictions with 0 mismatches), then the
held-out day once. PASS = fold mean gain >= +0.30 and each mouse >= -0.15.

Usage: FOLD=0 python scripts/run_exp156_t2_decoder_select.py
"""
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
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import build, fuse_t  # noqa: E402
from scripts.run_exp152_t2_identifiers import TAU_ANCHOR, CACHE_B, FOLD  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, exact_png  # noqa: E402

G = 2408
TAUS = (0.12, 0.17, 0.24, 0.32, 0.40)
MODES = ("all", 1, 5, 10, 20)
PASS_MEAN, PASS_FLOOR = 0.30, -0.15
OUT = RUNS / "exp156_t2_decoder_select" / f"f{FOLD}"
# Per-fold shipped lock (fold 0: tau 0.24, gamma2 0.5; fold 1: tau 0.17, gamma2 1.0). Taken from the
# locked exp122 report, not hard-coded from fold 0.
_LOCK = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())["inner_lock"]
TAU_SHIP = float(_LOCK["tau_star"])
G1 = float(_LOCK["gamma_star"])
G2 = float(_LOCK["gamma2_star"])


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e156] {msg}", flush=True)


def decode(L, tau, mode, U):
    """L: (G,G) fused logits; U: (G,G) utility U[c,g]. Returns predicted glyph index per query."""
    P = posterior(L.astype(np.float32), tau)
    if mode == "all":
        return (P @ U.T).argmax(1)
    K = int(mode)
    pred = np.empty(P.shape[0], np.int64)
    top = np.argpartition(-P, K - 1, axis=1)[:, :K]
    for q in range(P.shape[0]):
        S = top[q]
        w = P[q, S]
        w = w / max(w.sum(), 1e-12)
        sub = U[np.ix_(S, S)]                    # sub[c, g] for c, g in S
        pred[q] = S[int((sub @ w).argmax())]
    return pred


def main():
    t0 = time.time()
    C = build()
    ids, pix, memo, U2 = C["ids"], C["pix"], C["memo"], C["U2"]
    U = np.asarray(U2, np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"experiment": "EXP156_T2_DECODER_SELECT", "fold": FOLD, "ALLOW_KAGGLE_SUBMIT": False,
              "lock": {"tau_ship": TAU_SHIP, "gamma": G1, "gamma2": G2},
              "grid": {"taus": TAUS, "modes": [str(m) for m in MODES]}, "inner": {}}
    assert TAU_SHIP in TAUS
    log(f"fold {FOLD} locked shipped: tau {TAU_SHIP} gamma {G1} gamma2 {G2}")

    # ---- PREFLIGHT (no scoring): shipped decode must reproduce the cached fold predictions
    for m in MICE:
        L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        pred_ship = decode(L_ship, TAU_SHIP, "all", U)
        ref = np.load(CACHE_B / f"pred_T2_1_boosted_lda_{m}.npy")
        mism = int((pred_ship != ref).sum())
        pa = decode(C["LB"][m].astype(np.float32), TAU_ANCHOR, "all", U)
        mism_a = int((pa != np.load(CACHE_B / f"pred_T2_1_anchor_alpha0_{m}.npy")).sum())
        log(f"preflight {m}: shipped mismatches {mism}, anchor mismatches {mism_a}")
        if mism or mism_a:
            report["verdict"] = "PREFLIGHT_FAIL"
            (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
            raise SystemExit(f"preflight failed {m}: shipped {mism}, anchor {mism_a}")

    # ---- INNER (selection only)
    cell_ocf = {}
    for m in MICE:
        for v in range(3):
            Lship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy()
            truth_ocf = None
            for tau in TAUS:
                for mode in MODES:
                    pred = decode(Lship, tau, mode, U)
                    cell_ocf[(tau, mode, m, v)] = float(exact_png(ids[pred], ids, pix, memo).mean())
            ship = cell_ocf[(TAU_SHIP, "all", m, v)]
            log(f"inner {m} v{v}: shipped {ship:.3f}; best cell "
                f"{max(cell_ocf[(t, mo, m, v)] for t in TAUS for mo in MODES):.3f}")
    base = {(m, v): cell_ocf[(TAU_SHIP, "all", m, v)] for m in MICE for v in range(3)}
    gains = {(tau, mode): float(np.mean([cell_ocf[(tau, mode, m, v)] - base[(m, v)]
                                         for m in MICE for v in range(3)]))
             for tau in TAUS for mode in MODES}
    best = max(gains, key=lambda k: (round(gains[k], 9), k == (TAU_SHIP, "all")))
    report["inner"] = {"gains": {f"tau{t}_mode{mo}": g for (t, mo), g in gains.items()},
                       "selected": {"tau": best[0], "mode": str(best[1])},
                       "cell_ocf": {f"tau{t}_mode{mo}_{m}_v{v}": x for (t, mo, m, v), x in cell_ocf.items()}}
    log(f"inner selected tau={best[0]} mode={best[1]} mean gain {gains[best]:+.4f}")

    if best == (TAU_SHIP, "all"):
        report["verdict"] = "KILL_INNER_SHIPPED_BEST"
        (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
        log("shipped decode is inner-best -> stop before outer day")
        return

    # ---- OUTER (one read, selected setting only)
    tau_s, mode_s = best
    per, gains_m = {}, []
    from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
    cand_all, base_all = [], []
    for m in MICE:
        L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        pred_ship = decode(L_ship, TAU_SHIP, "all", U)
        ref = np.load(CACHE_B / f"pred_T2_1_boosted_lda_{m}.npy")
        assert int((pred_ship != ref).sum()) == 0, f"outer shipped preflight failed {m}"
        pa = decode(C["LB"][m].astype(np.float32), TAU_ANCHOR, "all", U)
        assert int((pa != np.load(CACHE_B / f"pred_T2_1_anchor_alpha0_{m}.npy")).sum()) == 0, \
            f"anchor preflight failed {m}"
        pred_sel = decode(L_ship, tau_s, mode_s, U)
        s_ship = exact_png(ids[pred_ship], ids, pix, memo)
        s_sel = exact_png(ids[pred_sel], ids, pix, memo)
        g = float((s_sel - s_ship).mean())
        gains_m.append(g)
        per[m] = dict(ocf_ship=float(s_ship.mean()), ocf_sel=float(s_sel.mean()), gain=g,
                      pred_changes=int((pred_sel != pred_ship).sum()))
        cand_all.append(np.asarray(s_sel, np.float64))
        base_all.append(np.asarray(s_ship, np.float64))
        log(f"outer {m}: shipped {s_ship.mean():.4f} selected {s_sel.mean():.4f} gain {g:+.4f}")
    mean_gain = float(np.mean(gains_m))
    passed = bool(mean_gain >= PASS_MEAN and min(gains_m) >= PASS_FLOOR)
    zstat = paired_sample_bootstrap_z(np.concatenate(cand_all), np.concatenate(base_all))
    report["outer"] = dict(tau=tau_s, mode=str(mode_s), per_mouse=per, mean_gain=mean_gain,
                           floor_ok=bool(min(gains_m) >= PASS_FLOOR), paired_bootstrap=zstat)
    log(f"outer paired bootstrap (both mice pooled, per-sample): {zstat}")
    report["verdict"] = "PASS_TO_FOLD1" if passed else "KILL_OUTER"
    report["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(json.dumps({"selected": {"tau": tau_s, "mode": str(mode_s)}, "mean_gain": mean_gain,
                    "verdict": report["verdict"]}, default=float))


if __name__ == "__main__":
    main()
