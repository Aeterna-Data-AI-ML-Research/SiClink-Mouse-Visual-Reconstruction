"""EXP191 — T2 pseudo-label precision on top of the EXP182 LDA self-training (fixed refit st_rho0.6_kap1.0_a0.5).

Tag: TRANSDUCTIVE (unlabeled target-day spikes + the model's own pseudo-labels; docs/compliance.md).

Only WHICH target rows become pseudo-labels changes; the refit (LdaDay.z_st, kappa 1.0, alpha 0.5,
rho 0.6 budget) is EXP182's. All arms start from P0, pred0 = mbr(L_live) (EXP168 live stack).
  ctrl    EXP182 as shipped: rows ranked by max posterior, one per glyph (e168.pseudo), top 0.6*G.
  margin  rank by posterior margin log p1 - log p2 instead of p1; one per glyph; top 0.6*G.
  agree   keep rows whose MBR label equals the argmax of the shipped LDA view (z_ship); then ctrl ranking.
  mutual  mutual-best pairs of the Sinkhorn posterior P0: g = argmax_g P0[q], q = argmax_q P0[:, g];
          label g; capped at 0.6*G by p1.
  calib   soft: every glyph's best-margin row, KRR weighted by P(correct) from an isotonic fit of
          (correct ~ margin) on OTHER labelled days only (inner cell (m,v): the other inner cells;
          outer: all six inner cells). Rows with P(correct) < 0.05 dropped.
Pseudo-label precision is measured against truth (row q's true glyph is q; CV only, never used to select).

Protocol: INNER six mouse-day cells (two source days -> third), gain of each arm vs ctrl;
select among {margin, agree, mutual, calib} by maxmin over mice of the inner gain vs ctrl;
advance only if pooled inner gain > 0 and both mice >= 0. OUTER: held-out day, every arm read
(diagnostic), decision on the inner-selected arm only, paired glyph bootstrap vs ctrl.
Asserts: ctrl outer reproduces the EXP182 confirm scores (f0 47.8682/34.1374, f1 30.9865/37.7273).
Rule 1 (pooled over folds, done in the report): pooled Δ>0, z>=1.5, worst mouse >= -0.5, no negative fold.

Usage (siclink-bci venv): FOLD=0 python scripts/run_exp191_t2_pl_precision.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")

import scripts.run_exp182_t2_lda_self_train as e182  # noqa: E402
from scripts.run_exp182_t2_lda_self_train import LdaDay, LIVE, MICE, G, e168, np_  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import Cfg, build, fuse_t  # noqa: E402
from scripts.run_exp152_t2_identifiers import FOLD  # noqa: E402
from siclink.exp121_core.common import RUNS, exact_png, fold_ctx, kernel_t2, load_train  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

RHO, KAP, ALPHA = 0.6, 1.0, 0.5
ARMS = ("ctrl", "margin", "agree", "mutual", "calib")
NEW = ARMS[1:]
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))
OUT = RUNS / "exp191_t2_pl_precision" / f"f{FOLD}"
EXP182_CONFIRM = {0: {"mice1": 47.8682, "mice2": 34.1374}, 1: {"mice1": 30.9865, "mice2": 37.7273}}
TRUTH = np.arange(G)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e191] {msg}", flush=True)


def margin_of(P):
    lp = np.log(np.maximum(P, 1e-30))
    t2 = np.partition(lp, -2, axis=1)[:, -2:]
    return t2[:, 1] - t2[:, 0]


def one_per_glyph(score, labels, cap):
    rows, seen = [], set()
    for q in np.argsort(-score):
        if labels[q] in seen:
            continue
        seen.add(int(labels[q]))
        rows.append(q)
        if len(rows) >= cap:
            break
    rows = np.asarray(rows, dtype=int)
    return rows, labels[rows]


def fit_w(lday, rows, labels, kappa, w):
    e = lday.q[rows] - lday.P[labels]
    mu = (w[:, None] * e).sum(0) / w.sum()
    A = lday.K[np.ix_(labels, labels)] + lday.lam * kappa * np.diag(1.0 / np.maximum(w, 1e-3))
    a = np.linalg.solve(A, e - mu)
    return lday.P + lday.K[:, labels] @ a + mu


def z_st_w(lday, rows, labels, kappa, w):
    """EXP182 LdaDay.z_st with per-row KRR weights (cross-fitted halves as in z_st)."""
    half = np.arange(len(rows)) % 2 == 0
    L = lday.logits(lday.q, fit_w(lday, rows, labels, kappa, w))
    for h in (half, ~half):
        L[rows[h]] = lday.logits(lday.q[rows[h]], fit_w(lday, rows[~h], labels[~h], kappa, w[~h]))
    return e182.zrow(L).astype(np.float32)


def selections(P0, pred0, lday, iso):
    cap = int(RHO * G)
    p1 = P0.max(1)
    top1 = P0.argmax(1)
    mg = margin_of(P0)
    out = {"ctrl": (*e168.pseudo(P0, pred0, RHO), None)}
    out["margin"] = (*one_per_glyph(mg, pred0, cap), None)
    ok = pred0 == lday.z_ship.argmax(1)
    s = np.where(ok, p1, -np.inf)
    r, lab = one_per_glyph(s, pred0, cap)
    keep = ok[r]
    out["agree"] = (r[keep], lab[keep], None)
    best_row = P0.argmax(0)                       # per glyph: its argmax row
    mut = best_row[top1] == np.arange(G)
    r = np.flatnonzero(mut)
    r = r[np.argsort(-p1[r])][:cap]
    out["mutual"] = (r, top1[r], None)
    if iso is not None:
        r, lab = one_per_glyph(mg, pred0, G)
        w = iso.predict(mg[r])
        keep = w >= 0.05
        out["calib"] = (r[keep], lab[keep], w[keep])
    return out


def arm_L(lday, L_live, L_base, sel):
    rows, labels, w = sel
    Z = lday.z_st(rows, labels, KAP) if w is None else z_st_w(lday, rows, labels, KAP, w)
    return L_live + ALPHA * add_evidence(L_base, Z, None)


def precision(sel):
    rows, labels, w = sel
    c = labels == TRUTH[rows]
    if w is None:
        return dict(n=int(len(rows)), precision=float(c.mean()) if len(rows) else None)
    return dict(n=int(len(rows)), eff_n=float(w.sum()), precision=float(c.mean()),
                weighted_precision=float((w * c).sum() / w.sum()))


def fit_iso(pairs):
    x = np.concatenate([p[0] for p in pairs])
    y = np.concatenate([p[1] for p in pairs]).astype(float)
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(x, y)


def main():
    t0 = time.time()
    C = build()
    ids, pix, memo = C["ids"], C["pix"], C["memo"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    sessions = [*ctx["train_sessions"], ctx["heldout_session"]]
    kernel = kernel_t2(FOLD)
    H = e182.tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    G1, G2 = e168.G1, e168.G2
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"experiment": "EXP191_T2_PL_PRECISION", "tag": "TRANSDUCTIVE", "fold": FOLD,
           "refit": dict(rho=RHO, kappa=KAP, alpha=ALPHA), "ALLOW_KAGGLE_SUBMIT": False}
    counts, feats = {}, {}
    for m in MICE:
        counts[m] = [load_train(m, s)[0][ids].sum(-1).astype(np.float32) for s in sessions]
        feats[m] = e182.mouse_feats(m, ctx)

    # ---- INNER: build every cell's live state first (calibration needs the other cells' margins)
    cells = {}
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
            P0, pred0 = e168.mbr(L_live, U)
            cells[(m, v)] = dict(lday=LdaDay(cfg, kernel), L_live=L_live, L_base=L_base, P0=P0, pred0=pred0,
                                 calib=(margin_of(P0), pred0 == TRUTH))
    score, prec = {}, {}
    for (m, v), c in cells.items():
        iso = fit_iso([cc["calib"] for k, cc in cells.items() if k != (m, v)])
        sels = selections(c["P0"], c["pred0"], c["lday"], iso)
        for arm, sel in sels.items():
            _, p = e168.mbr(arm_L(c["lday"], c["L_live"], c["L_base"], sel), U)
            score[(arm, m, v)] = float(exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS).mean())
            prec[(arm, m, v)] = precision(sel)
        log(f"inner {m} v{v}: " + " ".join(
            f"{a} {score[(a, m, v)]:.3f} (n {prec[(a, m, v)]['n']}, prec {prec[(a, m, v)]['precision']:.3f})" for a in ARMS))
    gain = {a: {m: float(np.mean([score[(a, m, v)] - score[("ctrl", m, v)] for v in range(3)])) for m in MICE} for a in ARMS}
    pooled = {a: float(np.mean(list(gain[a].values()))) for a in ARMS}
    sel_arm = max(NEW, key=lambda a: (min(gain[a].values()), pooled[a]))
    rep["inner"] = dict(scores={f"{a}|{m}|v{v}": x for (a, m, v), x in score.items()},
                        precision={f"{a}|{m}|v{v}": x for (a, m, v), x in prec.items()},
                        gain_vs_ctrl_per_mouse=gain, gain_vs_ctrl_pooled=pooled, selected=sel_arm)
    advance = pooled[sel_arm] > 0 and min(gain[sel_arm].values()) >= 0
    log(f"inner gains vs ctrl: " + "; ".join(f"{a} {pooled[a]:+.3f} {gain[a]}" for a in NEW))
    log(f"inner selected {sel_arm} (maxmin) advance={advance}")

    # ---- OUTER: held-out day; all arms read, decision on the selected arm
    iso = fit_iso([c["calib"] for c in cells.values()])
    outer, vec = {}, {a: [] for a in ARMS}
    for m in MICE:
        Xs, uw = feats[m]
        cfg = Cfg(Xs, uw[3], 3, [0, 1, 2], [0, 1, 2], H)
        np.testing.assert_allclose(np_(cfg.lz()), np.asarray(C["ZL"][m], np.float64), atol=1e-4)
        L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        L_base = C["LB"][m].astype(np.float32)
        day = e168.Day(counts[m], [0, 1, 2], 3, kernel)
        L_live = e168.selftrain_L(day, L_ship, L_base, U, *LIVE[1:])
        lday = LdaDay(cfg, kernel)
        P0, pred0 = e168.mbr(L_live, U)
        for arm, sel in selections(P0, pred0, lday, iso).items():
            _, p = e168.mbr(arm_L(lday, L_live, L_base, sel), U)
            s = exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS)
            vec[arm].append(np.asarray(s, np.float64))
            outer[f"{arm}|{m}"] = dict(ocf=float(s.mean()), **precision(sel))
        assert abs(outer[f"ctrl|{m}"]["ocf"] - EXP182_CONFIRM[FOLD][m]) < 1e-3, (m, outer[f"ctrl|{m}"]["ocf"])
        log(f"outer {m}: " + " ".join(f"{a} {outer[f'{a}|{m}']['ocf']:.4f} (n {outer[f'{a}|{m}']['n']}, "
                                      f"prec {outer[f'{a}|{m}']['precision']:.3f})" for a in ARMS))
    ctrl = np.concatenate(vec["ctrl"])
    rep["outer"] = dict(per_arm=outer, vs_ctrl={})
    for a in NEW:
        d = {m: outer[f"{a}|{m}"]["ocf"] - outer[f"ctrl|{m}"]["ocf"] for m in MICE}
        rep["outer"]["vs_ctrl"][a] = dict(per_mouse=d, pooled=float(np.mean(list(d.values()))),
                                          **paired_sample_bootstrap_z(np.concatenate(vec[a]), ctrl, seed=191 + FOLD))
    r = rep["outer"]["vs_ctrl"][sel_arm]
    rep["selected"] = sel_arm
    rep["verdict"] = ("KILL_INNER" if not advance else
                      "OUTER_POS" if r["pooled"] > 0 and min(r["per_mouse"].values()) >= -0.5 else "KILL_OUTER")
    rep["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=2, default=float))
    np.savez_compressed(OUT / "outer_per_sample.npz", **{f"{a}_{m}": vec[a][i] for a in ARMS for i, m in enumerate(MICE)})
    log(f"outer vs ctrl: " + "; ".join(f"{a} {v['pooled']:+.4f} z {v.get('z', 0):.2f}" for a, v in rep['outer']['vs_ctrl'].items()))
    log(f"verdict {rep['verdict']} selected {sel_arm} ({rep['wall_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
