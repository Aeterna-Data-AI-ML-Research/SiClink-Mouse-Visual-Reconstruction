"""EXP182 — T2 self-training of the EXP122B LDA templates on the target day, on top of the live EXP168 stack.

Tag: TRANSDUCTIVE (unlabeled target-day spikes + the model's own pseudo-labels; docs/compliance.md).

Why: EXP168 self-trained only the Poisson view rates and moved the LB (+0.083, CV->LB 0.76); its oracle ceiling was
~+1.7 inner. The EXP122B LDA term (gamma2 0.5-1.0) still uses source-day KRR templates P with no target-day shift.
Here the same recipe is applied in the 10U feature space:
  1. Live logits L_live = EXP168 fixed setting (st_rho0.4_kap4.0_r2_a0.25) on top of L_ship (EXP122B fuse).
  2. Pseudo rows: top-rho rows by max posterior of L_live, one row per glyph.
  3. P_st = P + KRR(image kernel, ridge lam*kappa) of pseudo-row residuals (target repeat-mean minus P[label]),
     cross-fitted in two halves (a pseudo row never scores against templates fitted on its own features).
  4. Z_st = row-z LDA logits with P_st and the shipped precision A.
Arms: add_{a}: L_live + a * add_evidence(L_base, Z_st, None); ctrl_{a}: same with the shipped Z (no self-training);
      oracle: true labels for the pseudo rows (ceiling, never selectable).
Protocol (EXP168): INNER selects on six mouse-day cells (two source days -> third) by mean paired exact PNG gain over
L_live; advance only if a self-training arm wins with gain >= +0.10; outer = one read on the held-out day.
Asserts: Cfg.lz() rebuilt here equals the cached ZLIN / ZL; L_ship decode equals the cached EXP122B preds.

Usage (siclink-bci venv): FOLD=0 python scripts/run_exp182_t2_lda_self_train.py   (INNER_ONLY=1 stops before outer)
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

import scripts.run_exp168_t2_self_train as e168  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import Cfg, build, build_x10, fuse_t, tens  # noqa: E402
from scripts.run_exp152_t2_identifiers import CACHE_B, FOLD  # noqa: E402
from siclink.exp121_core.common import MICE, RUNS, exact_png, fold_ctx, kernel_t2, load_train  # noqa: E402

G = 2408
LIVE = ("st", 0.4, 4.0, 2, 0.25)           # EXP168 shipped setting
RHOS = (0.2, 0.4, 0.6)
KAPPAS = (1.0, 4.0)
ALPHAS = (0.1, 0.25, 0.5)
ADVANCE, PASS_MEAN, PASS_FLOOR = 0.10, 0.30, -0.15
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))
INNER_ONLY = os.environ.get("INNER_ONLY", "0") == "1"
SELECT = os.environ.get("SELECT", "mean")       # mean | maxmin (max over settings of the worse mouse's inner gain)
CONFIRM = os.environ.get("CONFIRM")             # fixed setting string: skip inner, outer read only
OUT = RUNS / "exp182_t2_lda_self_train" / f"f{FOLD}" / ((f"confirm_{CONFIRM}" if CONFIRM else SELECT) + ("_em" if os.environ.get("EM") == "1" else ""))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e182] {msg}", flush=True)


def np_(t):
    return t.detach().cpu().double().numpy() if hasattr(t, "detach") else np.asarray(t, np.float64)


def zrow(L):
    return (L - L.mean(1, keepdims=True)) / np.maximum(L.std(1, keepdims=True), 1e-8)


class LdaDay:
    """Numpy view of one Cfg: templates P, precision A, target repeat-mean q; self-trained LDA logits."""

    def __init__(self, cfg, kernel):
        self.P, self.A, self.q = np_(cfg.P), np_(cfg.A), np_(cfg.Q.mean(1))
        self.K, self.lam = kernel["K_tt"].astype(np.float64), float(kernel["lam"])
        self.z_ship = zrow(self.logits(self.q, self.P))

    def logits(self, q, P):
        AP = P @ self.A
        return q @ AP.T - 0.5 * (AP * P).sum(1)

    def fit(self, rows, labels, kappa):
        e = self.q[rows] - self.P[labels]
        mu = e.mean(0)
        a = np.linalg.solve(self.K[np.ix_(labels, labels)] + self.lam * kappa * np.eye(len(labels)), e - mu)
        return self.P + self.K[:, labels] @ a + mu

    def z_st(self, rows, labels, kappa):
        half = np.arange(len(rows)) % 2 == 0
        L = self.logits(self.q, self.fit(rows, labels, kappa))
        for h in (half, ~half):
            L[rows[h]] = self.logits(self.q[rows[h]], self.fit(rows[~h], labels[~h], kappa))
        return zrow(L).astype(np.float32)


EM = os.environ.get("EM", "0") == "1"   # add round-2 arms: st2 (LDA refit from round-1 pseudo-labels) and joint


def candidates(lday, L_live, L_base, U, day=None, L_ship=None):
    for a in ALPHAS:
        yield ("ctrl", 0, 0, a), L_live + a * add_evidence(L_base, lday.z_ship.astype(np.float32), None)
    P0, pred0 = e168.mbr(L_live, U)
    for rho, kappa in itertools.product(RHOS, KAPPAS):
        for arm in ("st", "oracle"):
            rows, labels = e168.pseudo(P0, pred0, rho, truth=arm == "oracle")
            Z = lday.z_st(rows, labels, kappa)
            for a in ALPHAS:
                L1 = L_live + a * add_evidence(L_base, Z, None)
                yield (arm, rho, kappa, a), L1
                if EM and arm == "st" and day is not None:
                    P1, pred1 = e168.mbr(L1, U)
                    rows1, labels1 = e168.pseudo(P1, pred1, rho)
                    Z2 = add_evidence(L_base, lday.z_st(rows1, labels1, kappa), None)
                    yield ("st2", rho, kappa, a), L_live + a * Z2
                    R2 = add_evidence(L_base, day.r_term(*e168.pseudo(P1, pred1, LIVE[1]), LIVE[2]), None)
                    yield ("joint", rho, kappa, a), L_ship + LIVE[4] * R2 + a * Z2


def kstr(k):
    return f"{k[0]}_rho{k[1]}_kap{k[2]}_a{k[3]}"


def mouse_feats(mouse, ctx):
    """Replicates scripts/run_exp151_t2_ridge_identifier.build() feature prep (Xs, unit weights)."""
    from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead  # noqa: E402
    ids = ctx["ids"]
    X, _ = build_x10(mouse, ctx, [0, 1, 2, 3], "r0123")
    X = [x.reshape(G, 4, -1) for x in X]
    sd = [x.std((0, 1)) for x in X]
    ref = np.mean(sd[:3], 0)
    Xs = [tens((x / np.maximum(s, 1e-6) * ref).astype(np.float32)) for x, s in zip(X, sd)]
    uw = [unit_w_dead(split_half_reliability(load_train(mouse, s)[0][ids].astype(np.float32)), 0.25)
          for s in [*ctx["train_sessions"], ctx["heldout_session"]]]
    return Xs, uw


def main():
    t0 = time.time()
    C = build()
    ids, pix, memo = C["ids"], C["pix"], C["memo"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    G1, G2 = e168.G1, e168.G2
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"experiment": "EXP182_T2_LDA_SELF_TRAIN", "tag": "TRANSDUCTIVE", "fold": FOLD, "live": LIVE,
           "grid": {"rhos": RHOS, "kappas": KAPPAS, "alphas": ALPHAS}, "ALLOW_KAGGLE_SUBMIT": False}
    counts, feats = {}, {}
    for m in MICE:
        counts[m] = [load_train(m, s)[0][ids].sum(-1).astype(np.float32) for s in sessions]
        feats[m] = mouse_feats(m, ctx)

    if CONFIRM:
        arm, rho, kap, a = CONFIRM.split("_")
        best = (arm, float(rho[3:]), float(kap[3:]), float(a[1:]))
        assert arm in ("st", "st2", "joint")
        rep["confirm"] = CONFIRM
        return outer(rep, best, C, U, counts, feats, kernel, H, ids, pix, memo, t0)

    # ---- INNER
    cell, base = {}, {}
    for m in MICE:
        Xs, uw = feats[m]
        for v in range(3):
            src = [d for d in range(3) if d != v]
            cfg = Cfg(Xs, uw[v], v, src, src, H)
            np.testing.assert_allclose(np_(cfg.lz()), np_(C["ZLIN"][m][v]), atol=1e-4)
            L_ship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            day = e168.Day(counts[m], src, v, kernel)
            L_live = e168.selftrain_L(day, L_ship, L_base, U, *LIVE[1:])
            lday = LdaDay(cfg, kernel)
            np.testing.assert_allclose(lday.z_ship, np_(C["ZLIN"][m][v]), atol=5e-3)  # fp32 cache vs fp64 recompute: max |d| 0.002 seen
            _, p0 = e168.mbr(L_live, U)
            base[(m, v)] = float(exact_png(ids[p0], ids, pix, memo, n_workers=N_WORKERS).mean())
            for k, L in candidates(lday, L_live, L_base, U, day, L_ship):
                _, p = e168.mbr(L, U)
                cell[(k, m, v)] = float(exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS).mean())
            best = max((x - base[(m, v)], kk) for (kk, mm, vv), x in cell.items() if (mm, vv) == (m, v) and kk[0] != "oracle")
            log(f"inner {m} v{v}: live {base[(m, v)]:.3f}; best non-oracle {best[0]:+.3f} {kstr(best[1])}")
    keys = sorted({k for (k, _, _) in cell})
    gains = {k: float(np.mean([cell[(k, m, v)] - base[(m, v)] for m in MICE for v in range(3)])) for k in keys}
    per_mouse = {k: {m: float(np.mean([cell[(k, m, v)] - base[(m, v)] for v in range(3)])) for m in MICE} for k in keys}
    crit = (lambda k: gains[k]) if SELECT == "mean" else (lambda k: min(per_mouse[k].values()))
    best = max((k for k in keys if k[0] != "oracle"), key=lambda k: (round(crit(k), 9), -k[3]))
    rep["inner"] = {"base": {f"{m}_v{v}": x for (m, v), x in base.items()},
                    "gains": {kstr(k): g for k, g in gains.items()},
                    "per_mouse": {kstr(k): g for k, g in per_mouse.items()},
                    "best_oracle": max((g, kstr(k)) for k, g in gains.items() if k[0] == "oracle"),
                    "best_ctrl": max((g, kstr(k)) for k, g in gains.items() if k[0] == "ctrl"),
                    "selected": kstr(best), "selected_gain": gains[best]}
    log(f"inner selected {kstr(best)} gain {gains[best]:+.4f} per mouse {per_mouse[best]}; "
        f"ctrl {rep['inner']['best_ctrl']}; oracle {rep['inner']['best_oracle']}")
    if best[0] not in ("st", "st2", "joint") or gains[best] < ADVANCE:
        rep["verdict"] = "KILL_INNER_NO_ADVANCE"
    elif INNER_ONLY:
        rep["verdict"] = "INNER_ADVANCE_OUTER_NOT_RUN"
    else:
        return outer(rep, best, C, U, counts, feats, kernel, H, ids, pix, memo, t0)
    finish(rep, t0)


def finish(rep, t0):
    OUT.mkdir(parents=True, exist_ok=True)
    rep["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=2, default=float))
    log(f"verdict {rep['verdict']} ({rep['wall_s'] / 60:.1f} min)")


def outer(rep, best, C, U, counts, feats, kernel, H, ids, pix, memo, t0):
    G1, G2 = e168.G1, e168.G2
    if True:
        from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402
        per, gm, ca, ba = {}, [], [], []
        for m in MICE:
            Xs, uw = feats[m]
            cfg = Cfg(Xs, uw[3], 3, [0, 1, 2], [0, 1, 2], H)
            np.testing.assert_allclose(np_(cfg.lz()), np.asarray(C["ZL"][m], np.float64), atol=1e-4)
            L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
            _, ps = e168.mbr(L_ship, U)
            assert int((ps != np.load(CACHE_B / f"pred_T2_1_boosted_lda_{m}.npy")).sum()) == 0, f"preflight {m}"
            L_base = C["LB"][m].astype(np.float32)
            day = e168.Day(counts[m], [0, 1, 2], 3, kernel)
            L_live = e168.selftrain_L(day, L_ship, L_base, U, *LIVE[1:])
            L = dict(candidates(LdaDay(cfg, kernel), L_live, L_base, U, day, L_ship))[best]
            _, pl = e168.mbr(L_live, U)
            _, pc = e168.mbr(L, U)
            s0 = exact_png(ids[pl], ids, pix, memo, n_workers=N_WORKERS)
            s1 = exact_png(ids[pc], ids, pix, memo, n_workers=N_WORKERS)
            g = float((s1 - s0).mean())
            gm.append(g)
            ca.append(np.asarray(s1, np.float64))
            ba.append(np.asarray(s0, np.float64))
            per[m] = dict(ocf_live=float(s0.mean()), ocf_sel=float(s1.mean()), gain=g, changed=int((pc != pl).sum()))
            log(f"outer {m}: live {s0.mean():.4f} selected {s1.mean():.4f} gain {g:+.4f}")
        z = paired_sample_bootstrap_z(np.concatenate(ca), np.concatenate(ba))
        rep["outer"] = dict(per_mouse=per, mean_gain=float(np.mean(gm)), paired_bootstrap=z)
        rep["verdict"] = "PASS" if (np.mean(gm) >= PASS_MEAN and min(gm) >= PASS_FLOOR) else (
            "NONNEG" if min(gm) >= 0 else "KILL_OUTER")
        log(f"outer mean {np.mean(gm):+.4f} z {z.get('z')}")
    finish(rep, t0)


if __name__ == "__main__":
    main()
