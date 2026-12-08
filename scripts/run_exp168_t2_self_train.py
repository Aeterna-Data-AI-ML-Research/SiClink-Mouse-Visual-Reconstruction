"""EXP168 — T2 transductive self-training of the Poisson view rates on the target day (fold-wise, locked protocol).

Tag: TRANSDUCTIVE (uses unlabeled target-day spikes and the model's own pseudo-labels; docs/compliance.md).

Idea: the shipped T2 view term predicts target-day rates from source days plus one global gain per unit.
Self-training fits the day shift directly on the target day:
  1. Decode the target day with the shipped fused logits L_ship -> posterior P (tau_ship).
  2. Keep the top-rho rows by max P as pseudo-labels (one row per glyph).
  3. Fit target-day rates r_st = s_u * r_src + Delta, where s_u is a per-unit gain from pseudo rows and Delta is
     a KRR (image kernel, ridge lam*kappa) of the pseudo-row residuals. Cross-fitted in 2 halves so a pseudo row
     never scores against rates fitted on its own counts.
  4. R_st = gain_ll(target counts, r_st, w); fuse L = L_ship + alpha * add_evidence(L_base, R_st, None).
  5. Optional second round: re-pseudo-label from the fused L and refit.
Arms (all with the same fusion): ctrl = R built from r_src with the shipped global gain only (no self-training),
st = self-trained rates, oracle = same rows but true labels (diagnostic ceiling, never selectable).

Protocol (same as EXP151/156): INNER selects (arm in {ctrl, st}, rho, kappa, rounds, alpha) on six mouse-day cells
(two source days -> third day) by mean paired exact PNG gain over L_ship. Ties -> shipped. Advance to the outer
day only if the selected setting is a self-training arm with inner gain >= +0.10. Outer (one read): PASS =
fold mean gain >= +0.30 and each mouse >= -0.15, plus paired bootstrap z.

Usage: FOLD=0 python scripts/run_exp168_t2_self_train.py   (INNER_ONLY=1 stops before the outer day)
"""
import itertools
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
from scripts.run_exp152_t2_identifiers import CACHE_B, FOLD  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, kernel_t2, load_train  # noqa: E402
from siclink.exp28_krr_assign.features import krr, reliability  # noqa: E402

G = 2408
RHOS = (0.2, 0.4)
KAPPAS = (1.0, 4.0)
ROUNDS = (1, 2)
ALPHAS = (0.1, 0.25, 0.5)
ADVANCE, PASS_MEAN, PASS_FLOOR = 0.10, 0.30, -0.15
N_WORKERS = int(os.environ.get("N_WORKERS", "4"))
INNER_ONLY = os.environ.get("INNER_ONLY", "0") == "1"
OUT = RUNS / "exp168_t2_self_train" / f"f{FOLD}"
_LOCK = json.loads((RUNS / "exp122_t2_crossday" / f"REPORT_B_f{FOLD}.json").read_text())["inner_lock"]
TAU = float(_LOCK["tau_star"])
G1, G2 = float(_LOCK["gamma_star"]), float(_LOCK["gamma2_star"])


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e168] {msg}", flush=True)


def gain_ll(count, rate, w):
    rate = np.maximum(rate, 0.01)
    weighted = count * w
    return weighted @ np.log(rate).T - weighted.sum(1, keepdims=True) * np.log((rate * w).sum(1))


def mbr(L, U):
    P = posterior(L.astype(np.float32), TAU)
    return P, (P @ U.T).argmax(1)


class Day:
    """Source rates, reliability weights and target counts for one (mouse, source days -> target day) cell."""

    def __init__(self, counts, src, tgt, kernel):
        m = np.mean([counts[d].mean(1) for d in src], 0)                     # (G,U) per-trial mean, source days
        self.r_src = 0.75 * krr(m, kernel)[0] + 0.25 * m
        self.y = counts[tgt].sum(1).astype(np.float64)                      # (G,U) target counts over 4 trials
        self.n = counts[tgt].shape[1]
        gain = np.clip((self.y.mean(0) / self.n + 1e-3) / (self.r_src.mean(0) + 1e-3), 0.25, 4)
        self.r_ctrl = self.r_src * gain
        self.w = reliability(m, np.mean([counts[d][:, 0] for d in src], 0), kernel, power=0.75)
        self.K, self.lam = kernel["K_tt"], float(kernel["lam"])
        assert self.K.shape == (G, G)

    def fit_rates(self, rows, labels, kappa):
        yq = self.y[rows] / self.n
        rs = self.r_src[labels]
        s = np.clip(yq.sum(0) / np.maximum(rs.sum(0), 1e-6), 0.25, 4)
        e = yq - rs * s
        a = np.linalg.solve(self.K[np.ix_(labels, labels)] + self.lam * kappa * np.eye(len(labels)), e - e.mean(0))
        return np.maximum(self.r_src * s + self.K[:, labels] @ a + e.mean(0), 0.01)

    def r_term(self, rows, labels, kappa):
        """Cross-fitted self-trained Poisson term. rows/labels: pseudo set (unique labels)."""
        half = np.arange(len(rows)) % 2 == 0
        r_all = self.fit_rates(rows, labels, kappa)
        R = gain_ll(self.y, r_all, self.w)
        for h in (half, ~half):
            r_other = self.fit_rates(rows[~h], labels[~h], kappa)
            R[rows[h]] = gain_ll(self.y[rows[h]], r_other, self.w)
        return R.astype(np.float32)


def pseudo(P, pred, rho, truth=False):
    conf = P.max(1)
    order = np.argsort(-conf)
    rows, seen = [], set()
    lab = np.arange(G) if truth else pred
    for q in order:
        if lab[q] in seen:
            continue
        seen.add(int(lab[q]))
        rows.append(q)
        if len(rows) >= int(rho * G):
            break
    rows = np.asarray(rows)
    return rows, lab[rows]


def candidates(day, L_ship, L_base, U):
    """Yield (key, fused L) for every arm/setting. Pseudo rows for round 1 come from L_ship."""
    R0 = gain_ll(day.y, day.r_ctrl, day.w).astype(np.float32)
    for a in ALPHAS:
        yield ("ctrl", 0, 0, 0, a), L_ship + a * add_evidence(L_base, R0, None)
    P0, pred0 = mbr(L_ship, U)
    for rho, kappa in itertools.product(RHOS, KAPPAS):
        for arm in ("st", "oracle"):
            rows, labels = pseudo(P0, pred0, rho, truth=arm == "oracle")
            R = day.r_term(rows, labels, kappa)
            for a in ALPHAS:
                L1 = L_ship + a * add_evidence(L_base, R, None)
                yield (arm, rho, kappa, 1, a), L1
                if arm == "st":
                    P1, pred1 = mbr(L1, U)
                    rows2, labels2 = pseudo(P1, pred1, rho)
                    R2 = day.r_term(rows2, labels2, kappa)
                    yield (arm, rho, kappa, 2, a), L_ship + a * add_evidence(L_base, R2, None)


def selftrain_L(day, L_ship, L_base, U, rho, kappa, rounds, alpha):
    """Single selected setting (used by the test refit/package script). Same maths as candidates()."""
    P, pred = mbr(L_ship, U)
    L = L_ship
    for _ in range(rounds):
        rows, labels = pseudo(P, pred, rho)
        L = L_ship + alpha * add_evidence(L_base, day.r_term(rows, labels, kappa), None)
        P, pred = mbr(L, U)
    return L


def parse_key(s):
    arm, rho, kap, r, a = s.split("_")
    return arm, float(rho[3:]), float(kap[3:]), int(r[1:]), float(a[1:])


def kstr(k):
    return f"{k[0]}_rho{k[1]}_kap{k[2]}_r{k[3]}_a{k[4]}"


def confirm(setting):
    """Outer-only read of one FIXED setting (no selection): both mice, held-out day, paired bootstrap."""
    from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
    t0 = time.time()
    key = parse_key(setting)
    assert key[0] == "st"
    C = build()
    ids, pix, memo = C["ids"], C["pix"], C["memo"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    kernel = kernel_t2(FOLD)
    per, gm, ca, ba = {}, [], [], []
    for m in MICE:
        counts = [load_train(m, s)[0][ids].sum(-1).astype(np.float32) for s in sessions]
        L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        _, ps = mbr(L_ship, U)
        assert int((ps != np.load(CACHE_B / f"pred_T2_1_boosted_lda_{m}.npy")).sum()) == 0, f"preflight failed {m}"
        L = selftrain_L(Day(counts, [0, 1, 2], 3, kernel), L_ship, C["LB"][m].astype(np.float32), U, *key[1:])
        _, pc = mbr(L, U)
        s0 = exact_png(ids[ps], ids, pix, memo, n_workers=N_WORKERS)
        s1 = exact_png(ids[pc], ids, pix, memo, n_workers=N_WORKERS)
        g = float((s1 - s0).mean())
        gm.append(g)
        ca.append(np.asarray(s1, np.float64))
        ba.append(np.asarray(s0, np.float64))
        per[m] = dict(ocf_ship=float(s0.mean()), ocf_sel=float(s1.mean()), gain=g, changed=int((pc != ps).sum()))
        log(f"confirm {m}: shipped {s0.mean():.4f} selftrain {s1.mean():.4f} gain {g:+.4f}")
    z = paired_sample_bootstrap_z(np.concatenate(ca), np.concatenate(ba))
    rep = dict(experiment="EXP168_CONFIRM", fold=FOLD, setting=setting, per_mouse=per, mean_gain=float(np.mean(gm)),
               paired_bootstrap=z, no_negative_mouse=bool(min(gm) >= 0), wall_s=time.time() - t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"REPORT_confirm_{setting}.json").write_text(json.dumps(rep, indent=2, default=float))
    log(f"confirm fold {FOLD} {setting}: mean {rep['mean_gain']:+.4f} z {z}")


def main():
    if os.environ.get("CONFIRM"):
        return confirm(os.environ["CONFIRM"])
    t0 = time.time()
    C = build()
    ids, pix, memo = C["ids"], C["pix"], C["memo"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    kernel = kernel_t2(FOLD)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"experiment": "EXP168_T2_SELF_TRAIN", "tag": "TRANSDUCTIVE", "fold": FOLD, "ALLOW_KAGGLE_SUBMIT": False,
              "lock": {"tau": TAU, "gamma": G1, "gamma2": G2},
              "grid": {"rhos": RHOS, "kappas": KAPPAS, "rounds": ROUNDS, "alphas": ALPHAS}}
    counts = {m: [load_train(m, s)[0][ids].sum(-1).astype(np.float32) for s in sessions] for m in MICE}

    # ---- INNER
    cell, base = {}, {}
    for m in MICE:
        for v in range(3):
            src = [d for d in range(3) if d != v]
            L_ship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            day = Day(counts[m], src, v, kernel)
            _, p0 = mbr(L_ship, U)
            base[(m, v)] = float(exact_png(ids[p0], ids, pix, memo).mean())
            for k, L in candidates(day, L_ship, L_base, U):
                _, p = mbr(L, U)
                cell[(k, m, v)] = float(exact_png(ids[p], ids, pix, memo).mean())
            best_cell = max((x - base[(m, v)], kk) for (kk, mm, vv), x in cell.items() if (mm, vv) == (m, v) and kk[0] != "oracle")
            log(f"inner {m} v{v}: shipped {base[(m, v)]:.3f}; best non-oracle gain {best_cell[0]:+.3f} {kstr(best_cell[1])}")
    keys = sorted({k for (k, _, _) in cell})
    gains = {k: float(np.mean([cell[(k, m, v)] - base[(m, v)] for m in MICE for v in range(3)])) for k in keys}
    selectable = [k for k in keys if k[0] != "oracle"]
    best = max(selectable, key=lambda k: (round(gains[k], 9), -k[4]))
    report["inner"] = {"base": {f"{m}_v{v}": x for (m, v), x in base.items()},
                       "gains": {kstr(k): g for k, g in gains.items()},
                       "best_oracle": max(((g, kstr(k)) for k, g in gains.items() if k[0] == "oracle")),
                       "best_ctrl": max(((g, kstr(k)) for k, g in gains.items() if k[0] == "ctrl")),
                       "selected": kstr(best), "selected_gain": gains[best]}
    log(f"inner selected {kstr(best)} gain {gains[best]:+.4f}; ctrl best {report['inner']['best_ctrl']}; "
        f"oracle best {report['inner']['best_oracle']}")
    if best[0] != "st" or gains[best] < ADVANCE or gains[best] <= 0:
        report["verdict"] = "KILL_INNER_NO_ADVANCE"
    elif INNER_ONLY:
        report["verdict"] = "INNER_ADVANCE_OUTER_NOT_RUN"
    else:
        # ---- OUTER (one read): three source days -> held-out day
        from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
        per, gm, ca, ba = {}, [], [], []
        for m in MICE:
            L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
            _, ps = mbr(L_ship, U)
            ref = np.load(CACHE_B / f"pred_T2_1_boosted_lda_{m}.npy")
            assert int((ps != ref).sum()) == 0, f"outer shipped preflight failed {m}"
            day = Day(counts[m], [0, 1, 2], 3, kernel)
            L = dict(candidates(day, L_ship, C["LB"][m].astype(np.float32), U))[best]
            _, pc = mbr(L, U)
            s0, s1 = exact_png(ids[ps], ids, pix, memo), exact_png(ids[pc], ids, pix, memo)
            g = float((s1 - s0).mean())
            gm.append(g)
            ca.append(np.asarray(s1, np.float64))
            ba.append(np.asarray(s0, np.float64))
            per[m] = dict(ocf_ship=float(s0.mean()), ocf_sel=float(s1.mean()), gain=g, changed=int((pc != ps).sum()))
            log(f"outer {m}: shipped {s0.mean():.4f} selected {s1.mean():.4f} gain {g:+.4f}")
        z = paired_sample_bootstrap_z(np.concatenate(ca), np.concatenate(ba))
        mg = float(np.mean(gm))
        report["outer"] = dict(per_mouse=per, mean_gain=mg, paired_bootstrap=z)
        report["verdict"] = "PASS_TO_FOLD1" if (mg >= PASS_MEAN and min(gm) >= PASS_FLOOR) else "KILL_OUTER"
    report["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"verdict {report['verdict']} ({report['wall_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
