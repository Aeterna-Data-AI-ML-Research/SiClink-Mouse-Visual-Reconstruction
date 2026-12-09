"""EXP193 — T2 blend of EXP182 (LDA self-training) and EXP184 (EM round 2 'joint') logits.

Tag: TRANSDUCTIVE (target-day spikes + own pseudo-labels; docs/compliance.md). Decode-only blend.

Both fixed settings are rebuilt per cell exactly as scripts/run_exp182_t2_lda_self_train.py does:
  L182 = L_live + 0.5 * AE(L_base, z_st(pseudo(mbr(L_live), 0.6), kappa 1))           (st_rho0.6_kap1.0_a0.5)
  L184 = L_ship + 0.25 * AE(L_base, r_term(pseudo(P1, 0.4), 4.0))
                + 0.25 * AE(L_base, z_st(pseudo(P1, 0.6), kappa 1)),
         P1 = mbr(L_live + 0.25 * AE(L_base, z_st(pseudo(mbr(L_live), 0.6), 1)))      (joint_rho0.6_kap1.0_a0.25, EM=1)
Arms: blend_w: L = (1-w) L182 + w L184, w in {0, .25, .5, .75, 1}, then the shipped MBR decode;
      union: one LDA refit (alpha 0.5) on the union of the round-1 and round-2 pseudo-label sets
      (round-2 label wins on a glyph or row conflict).
Asserts: outer w=0 and w=1 reproduce the EXP182 / EXP184 confirm scores.
Protocol: INNER six mouse-day cells, maxmin over arms != w0 vs w0 (EXP182); advance if pooled > 0 and
both mice >= 0. OUTER every arm read once (diagnostic); decision on the selected arm; paired glyph
bootstrap vs EXP182. Also logged: exact-hit rate per arm and the 182-vs-184 top-1 agreement.

Usage (siclink-bci venv): FOLD=0 python scripts/run_exp193_t2_blend_182_184.py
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

import scripts.run_exp182_t2_lda_self_train as e182  # noqa: E402
from scripts.run_exp182_t2_lda_self_train import LdaDay, LIVE, MICE, G, e168, np_  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import Cfg, build, fuse_t, tens  # noqa: E402
from scripts.run_exp152_t2_identifiers import FOLD  # noqa: E402
from siclink.exp121_core.common import RUNS, exact_png, fold_ctx, kernel_t2, load_train  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

WS = (0.0, 0.25, 0.5, 0.75, 1.0)
ARMS = [f"w{w:g}" for w in WS] + ["union"]
NEW = [a for a in ARMS if a != "w0"]
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))
OUT = RUNS / "exp193_t2_blend_182_184" / f"f{FOLD}"
CONFIRM = {"w0": {0: {"mice1": 47.8682, "mice2": 34.1374}, 1: {"mice1": 30.9865, "mice2": 37.7273}},
           "w1": {0: {"mice1": 48.3076, "mice2": 33.9558}, 1: {"mice1": 30.5878, "mice2": 38.0335}}}
TRUTH = np.arange(G)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e193] {msg}", flush=True)


def AE(L_base, Z):
    return add_evidence(L_base, Z, None)


def union_sets(a, b):
    """Round-2 set b first; add round-1 rows whose row and glyph are still free."""
    rows, labs = list(b[0]), list(b[1])
    used_r, used_g = set(map(int, rows)), set(map(int, labs))
    for r, g in zip(*a):
        if int(r) not in used_r and int(g) not in used_g:
            rows.append(r)
            labs.append(g)
            used_r.add(int(r))
            used_g.add(int(g))
    return np.asarray(rows, int), np.asarray(labs, int)


def cell_logits(day, lday, L_ship, L_base, U):
    L_live = e168.selftrain_L(day, L_ship, L_base, U, *LIVE[1:])
    P0, pred0 = e168.mbr(L_live, U)
    s1 = e168.pseudo(P0, pred0, 0.6)
    Z1 = lday.z_st(*s1, 1.0)
    L182 = L_live + 0.5 * AE(L_base, Z1)
    L1 = L_live + 0.25 * AE(L_base, Z1)
    P1, pred1 = e168.mbr(L1, U)
    s2 = e168.pseudo(P1, pred1, 0.6)
    Z2 = AE(L_base, lday.z_st(*s2, 1.0))
    R2 = AE(L_base, day.r_term(*e168.pseudo(P1, pred1, LIVE[1]), LIVE[2]))
    L184 = L_ship + LIVE[4] * R2 + 0.25 * Z2
    Ls = {f"w{w:g}": ((1 - w) * L182 + w * L184).astype(np.float32) for w in WS}
    Ls["union"] = (L_live + 0.5 * AE(L_base, lday.z_st(*union_sets(s1, s2), 1.0))).astype(np.float32)
    return Ls


def score_cell(Ls, U, ids, pix, memo):
    preds = {a: e168.mbr(L, U)[1] for a, L in Ls.items()}
    sc = {a: np.asarray(exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS), np.float64) for a, p in preds.items()}
    return preds, sc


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
    rep = {"experiment": "EXP193_T2_BLEND_182_184", "tag": "TRANSDUCTIVE", "fold": FOLD, "arms": ARMS,
           "ALLOW_KAGGLE_SUBMIT": False}
    counts, feats = {}, {}
    for m in MICE:
        counts[m] = [load_train(m, s)[0][ids].sum(-1).astype(np.float32) for s in sessions]
        feats[m] = e182.mouse_feats(m, ctx)
    score, hit, agree = {}, {}, {}
    for m in MICE:
        Xs, uw = feats[m]
        for v in range(3):
            src = [d for d in range(3) if d != v]
            cfg = Cfg(Xs, uw[v], v, src, src, H)
            np.testing.assert_allclose(np_(cfg.lz()), np_(C["ZLIN"][m][v]), atol=1e-4)
            L_ship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], C["ZLIN"][m][v], G1, G2).detach().cpu().numpy().astype(np.float32)
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            day = e168.Day(counts[m], src, v, kernel)
            preds, sc = score_cell(cell_logits(day, LdaDay(cfg, kernel), L_ship, L_base, U), U, ids, pix, memo)
            for a in ARMS:
                score[(a, m, v)] = float(sc[a].mean())
                hit[(a, m, v)] = float((preds[a] == TRUTH).mean())
            agree[(m, v)] = float((preds["w0"] == preds["w1"]).mean())
            log(f"inner {m} v{v}: agree182/184 {100 * agree[(m, v)]:.1f}% | " +
                " ".join(f"{a} {score[(a, m, v)]:.3f}/{100 * hit[(a, m, v)]:.2f}%" for a in ARMS))
    gain = {a: {m: float(np.mean([score[(a, m, v)] - score[("w0", m, v)] for v in range(3)])) for m in MICE} for a in ARMS}
    pooled = {a: float(np.mean(list(gain[a].values()))) for a in ARMS}
    sel = max(NEW, key=lambda a: (min(gain[a].values()), pooled[a]))
    advance = pooled[sel] > 0 and min(gain[sel].values()) >= 0
    rep["inner"] = dict(scores={f"{a}|{m}|v{v}": x for (a, m, v), x in score.items()},
                        hit={f"{a}|{m}|v{v}": x for (a, m, v), x in hit.items()},
                        agree_182_184={f"{m}|v{v}": x for (m, v), x in agree.items()},
                        gain_vs_182_per_mouse=gain, gain_vs_182_pooled=pooled, selected=sel, advance=advance)
    log("inner gains vs 182: " + "; ".join(f"{a} {pooled[a]:+.3f} {gain[a]}" for a in NEW))
    log(f"inner selected {sel} (maxmin) advance={advance}")

    outer, vec = {}, {a: [] for a in ARMS}
    for m in MICE:
        Xs, uw = feats[m]
        cfg = Cfg(Xs, uw[3], 3, [0, 1, 2], [0, 1, 2], H)
        np.testing.assert_allclose(np_(cfg.lz()), np.asarray(C["ZL"][m], np.float64), atol=1e-4)
        L_ship = fuse_np(C["LB"][m], C["ZO"][m], C["ZL"][m], G1, G2)
        L_base = C["LB"][m].astype(np.float32)
        day = e168.Day(counts[m], [0, 1, 2], 3, kernel)
        preds, sc = score_cell(cell_logits(day, LdaDay(cfg, kernel), L_ship, L_base, U), U, ids, pix, memo)
        for a in ARMS:
            vec[a].append(sc[a])
            outer[f"{a}|{m}"] = dict(ocf=float(sc[a].mean()), hit=float((preds[a] == TRUTH).mean()))
        outer[f"agree_182_184|{m}"] = float((preds["w0"] == preds["w1"]).mean())
        for a in ("w0", "w1"):
            assert abs(outer[f"{a}|{m}"]["ocf"] - CONFIRM[a][FOLD][m]) < 1e-3, (a, m, outer[f"{a}|{m}"]["ocf"])
        log(f"outer {m}: agree182/184 {100 * outer[f'agree_182_184|{m}']:.1f}% | " +
            " ".join(f"{a} {outer[f'{a}|{m}']['ocf']:.4f}/{100 * outer[f'{a}|{m}']['hit']:.2f}%" for a in ARMS))
    base = np.concatenate(vec["w0"])
    rep["outer"] = dict(per_arm=outer, vs_182={})
    for a in NEW:
        d = {m: outer[f"{a}|{m}"]["ocf"] - outer[f"w0|{m}"]["ocf"] for m in MICE}
        rep["outer"]["vs_182"][a] = dict(per_mouse=d, pooled=float(np.mean(list(d.values()))),
                                         **paired_sample_bootstrap_z(np.concatenate(vec[a]), base, seed=193 + FOLD))
    r = rep["outer"]["vs_182"][sel]
    rep["selected"] = sel
    rep["verdict"] = ("KILL_INNER" if not advance else
                      "OUTER_POS" if r["pooled"] > 0 and min(r["per_mouse"].values()) >= -0.5 else "KILL_OUTER")
    rep["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=2, default=float))
    np.savez_compressed(OUT / "outer_per_sample.npz", **{f"{a}_{m}": vec[a][i] for a in ARMS for i, m in enumerate(MICE)})
    log("outer vs 182: " + "; ".join(f"{a} {v['pooled']:+.4f} z {v.get('z', 0):.2f}" for a, v in rep["outer"]["vs_182"].items()))
    log(f"verdict {rep['verdict']} selected {sel} ({rep['wall_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
