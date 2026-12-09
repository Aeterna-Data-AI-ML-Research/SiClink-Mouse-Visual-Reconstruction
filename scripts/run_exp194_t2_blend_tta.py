"""EXP194 — do the EXP192 (window-jitter TTA) and EXP193 (50/50 EXP182+EXP184 blend) T2 gains stack?

Tag: TRANSDUCTIVE (target-day spikes + own pseudo-labels), decode-side only; no model retrained.

Per variant v of the target-day raster (EXP192 X10Builder: shift k in -2..2, width w in {-1,+1}; all
source-fitted parameters frozen) both fixed settings are rebuilt (EXP193 recipe):
  L182_v = EXP182 st_rho0.6_kap1.0_a0.5,   L184_v = EXP184 joint_rho0.6_kap1.0_a0.25 (EM round 2).
Arms (logits averaged over the listed variants, then the shipped MBR decode):
  ctrl          L182, k0                                   (= EXP182)
  tta5_182      mean_k L182_k, k -2..2                     (= EXP192 tta_shift5)
  blend50       .5 L182 + .5 L184, k0                      (= EXP193 w0.5)
  blend50_tta5  mean_k (.5 L182_k + .5 L184_k), k -2..2
  blend50_width mean over {w-1, k0, w1} of the blend
Asserts (outer): ctrl == EXP182 confirm, tta5_182 == EXP192 tta_shift5, blend50 == EXP193 w0.5.
Protocol: INNER six cells, maxmin over non-ctrl arms vs ctrl (advance if pooled > 0 and both mice >= 0);
OUTER all arms read once (diagnostic), decision on the selected arm; paired glyph bootstrap vs EXP182.

Usage (siclink-bci venv): FOLD=0 python scripts/run_exp194_t2_blend_tta.py
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("FOLD", "0")

import scripts.run_exp122_t2_crossday as r122  # noqa: E402
from scripts.run_exp192_t2_window_tta import VARIANTS, X10Builder  # noqa: E402
from scripts.run_exp182_t2_lda_self_train import LdaDay, LIVE, MICE, G, e168, np_  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import Cfg, build, fuse_t, tens, zrow  # noqa: E402
from scripts.run_exp152_t2_identifiers import FOLD  # noqa: E402
from siclink.exp121_core.common import RUNS, exact_png, fold_ctx, kernel_t2  # noqa: E402
from siclink.exp121_core.metric import DEV, Metric  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

K5 = ["k-2", "k-1", "k0", "k1", "k2"]
ARMS = {"ctrl": ("182", ["k0"]), "tta5_182": ("182", K5), "blend50": ("blend", ["k0"]),
        "blend50_tta5": ("blend", K5), "blend50_width": ("blend", ["w-1", "k0", "w1"])}
NEW = [a for a in ARMS if a != "ctrl"]
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))
OUT = RUNS / "exp194_t2_blend_tta" / f"f{FOLD}"
PARITY = {"ctrl": {0: (47.8682, 34.1374), 1: (30.9865, 37.7273)},
          "tta5_182": {0: (48.9318, 34.3454), 1: (31.0449, 37.8987)},
          "blend50": {0: (48.3651, 34.1001), 1: (30.8586, 38.0469)}}
TRUTH = np.arange(G)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e194] {msg}", flush=True)


def AE(L_base, Z):
    return add_evidence(L_base, Z, None)


def both_logits(day, lday, L_ship, L_base, U):
    L_live = e168.selftrain_L(day, L_ship, L_base, U, *LIVE[1:])
    P0, pred0 = e168.mbr(L_live, U)
    Z1 = lday.z_st(*e168.pseudo(P0, pred0, 0.6), 1.0)
    L182 = L_live + 0.5 * AE(L_base, Z1)
    P1, pred1 = e168.mbr(L_live + 0.25 * AE(L_base, Z1), U)
    Z2 = AE(L_base, lday.z_st(*e168.pseudo(P1, pred1, 0.6), 1.0))
    R2 = AE(L_base, day.r_term(*e168.pseudo(P1, pred1, LIVE[1]), LIVE[2]))
    L184 = L_ship + LIVE[4] * R2 + 0.25 * Z2
    return {"182": L182.astype(np.float32), "blend": (0.5 * L182 + 0.5 * L184).astype(np.float32)}


def decode(Lv, U, ids, pix, memo):
    out = {}
    for arm, (kind, vs) in ARMS.items():
        _, p = e168.mbr(np.mean([Lv[v][kind] for v in vs], 0).astype(np.float32), U)
        out[arm] = (p, np.asarray(exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS), np.float64))
    return out


def main():
    t0 = time.time()
    C = build()
    ids, pix, memo = C["ids"], C["pix"], C["memo"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    G1, G2 = e168.G1, e168.G2
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    OUT.mkdir(parents=True, exist_ok=True)
    rep = {"experiment": "EXP194_T2_BLEND_TTA", "tag": "TRANSDUCTIVE", "fold": FOLD,
           "arms": {a: list(v) for a, v in ARMS.items()}, "ALLOW_KAGGLE_SUBMIT": False}
    need = sorted({v for _, vs in ARMS.values() for v in vs})
    score, hit, builders = {}, {}, {}
    for m in MICE:
        xb = builders[m] = X10Builder(m, ctx)
        for v in range(3):
            src = [d for d in range(3) if d != v]
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            Lv = {}
            for name in need:
                kind, k = VARIANTS[name]
                cfg = Cfg(xb.xs(v, kind, k), xb.uw[v], v, src, src, H)
                zl = cfg.lz()
                if name == "k0":
                    np.testing.assert_allclose(np_(zl), np_(C["ZLIN"][m][v]), atol=2e-3)
                L_ship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], zl, G1, G2).detach().cpu().numpy().astype(np.float32)
                Lv[name] = both_logits(e168.Day(xb.counts(v, kind, k), src, v, kernel), LdaDay(cfg, kernel), L_ship, L_base, U)
            for arm, (p, s) in decode(Lv, U, ids, pix, memo).items():
                score[(arm, m, v)] = float(s.mean())
                hit[(arm, m, v)] = float((p == TRUTH).mean())
            log(f"inner {m} v{v}: " + " ".join(f"{a} {score[(a, m, v)]:.3f}/{100 * hit[(a, m, v)]:.2f}%" for a in ARMS))
    gain = {a: {m: float(np.mean([score[(a, m, v)] - score[("ctrl", m, v)] for v in range(3)])) for m in MICE} for a in ARMS}
    pooled = {a: float(np.mean(list(gain[a].values()))) for a in ARMS}
    sel = max(NEW, key=lambda a: (min(gain[a].values()), pooled[a]))
    advance = pooled[sel] > 0 and min(gain[sel].values()) >= 0
    rep["inner"] = dict(scores={f"{a}|{m}|v{v}": x for (a, m, v), x in score.items()},
                        hit={f"{a}|{m}|v{v}": x for (a, m, v), x in hit.items()},
                        gain_vs_182_per_mouse=gain, gain_vs_182_pooled=pooled, selected=sel, advance=advance)
    log("inner gains vs 182: " + "; ".join(f"{a} {pooled[a]:+.3f} {gain[a]}" for a in NEW))
    log(f"inner selected {sel} (maxmin) advance={advance}")

    outer, vec = {}, {a: [] for a in ARMS}
    for mi, m in enumerate(MICE):
        xb = builders[m]
        L_base = C["LB"][m].astype(np.float32)
        nets = []
        for seed in r122.SEEDS:
            net = Metric(xb.X0[0].shape[-1] // 10, p_unit=r122.HP["p_unit"], gain_sd=r122.HP["gain_sd"],
                         width=r122.HP["width"], p_res=r122.HP["p_res"]).to(DEV)
            net.load_state_dict(torch.load(r122.CACHE / f"outer_{m}_s{seed}.pt", map_location="cpu",
                                           weights_only=False)["state"])
            nets.append(net.eval())
        Lv = {}
        for name in need:
            kind, k = VARIANTS[name]
            ct = Cfg(xb.xs(3, kind, k), xb.uw[3], 3, [0, 1, 2], [0, 1, 2], H)
            with torch.no_grad():
                ZO = zrow(torch.stack([r122.resid(n, ct, ink) for n in nets]).mean(0)).cpu().numpy()
            ZL = ct.lz().cpu().numpy()
            L_ship = fuse_np(C["LB"][m], ZO, ZL, G1, G2)
            Lv[name] = both_logits(e168.Day(xb.counts(3, kind, k), [0, 1, 2], 3, kernel), LdaDay(ct, kernel), L_ship, L_base, U)
        for arm, (p, s) in decode(Lv, U, ids, pix, memo).items():
            vec[arm].append(s)
            outer[f"{arm}|{m}"] = dict(ocf=float(s.mean()), hit=float((p == TRUTH).mean()))
        for a, ref in PARITY.items():
            assert abs(outer[f"{a}|{m}"]["ocf"] - ref[FOLD][mi]) < 1e-3, (a, m, outer[f"{a}|{m}"]["ocf"])
        log(f"outer {m}: " + " ".join(f"{a} {outer[f'{a}|{m}']['ocf']:.4f}/{100 * outer[f'{a}|{m}']['hit']:.2f}%" for a in ARMS))
    base = np.concatenate(vec["ctrl"])
    rep["outer"] = dict(per_arm=outer, vs_182={})
    for a in NEW:
        d = {m: outer[f"{a}|{m}"]["ocf"] - outer[f"ctrl|{m}"]["ocf"] for m in MICE}
        rep["outer"]["vs_182"][a] = dict(per_mouse=d, pooled=float(np.mean(list(d.values()))),
                                         **paired_sample_bootstrap_z(np.concatenate(vec[a]), base, seed=194 + FOLD))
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
