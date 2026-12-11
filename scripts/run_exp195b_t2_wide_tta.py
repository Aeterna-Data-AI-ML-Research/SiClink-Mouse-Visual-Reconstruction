"""EXP195b — wider T2 window test-time averaging on top of the live EXP192 stack.

Tag: TRANSDUCTIVE (target-day spikes only, label-free). Decode-side: no model is retrained.

Same machinery as EXP192 (scripts/run_exp192_t2_window_tta.py): for the target day only, the raw 25 x 10 ms
raster is transformed, every view that can be rebuilt from raw spikes is rebuilt with source parameters frozen
(X10, LDA view, EXP168 counts, EXP182 LDA self-training; OUTER also the EXP122 metric view ZO), and the final
EXP182 logits are averaged over variants before the shipped MBR decode.

Variants: shift k in -3..3 (zero fill) composed with a linear time stretch w in {-1, 0, +1} (width first, then
shift): 7 + 2 x 5 = 17 variants.
Arms (ctrl = tta_shift5 = the live EXP192 setting):
  tta_shift7   k -3..3, equal weights
  tta_grid15   k -2..2 x w -1..1 (15 variants), equal weights
  tta_shift5_c2  k -2..2, centre weight 2
  tta_grid15_c2  grid15 with the k=0,w=0 variant weighted 2
Protocol as EXP192: INNER six mouse-day cells, maxmin selection over the new arms vs ctrl (advance if pooled > 0
and both mice >= 0); OUTER all arms read once, decision on the selected arm; paired glyph bootstrap vs ctrl.
Asserts: k=0 X10 equals cached features; outer EXP182 single-variant k0 equals the EXP182 confirm score.

Usage (siclink-bci venv): FOLD=0 python scripts/run_exp195b_t2_wide_tta.py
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

import scripts.run_exp192_t2_window_tta as p192  # noqa: E402
import scripts.run_exp122_t2_crossday as r122  # noqa: E402
from scripts.run_exp182_t2_lda_self_train import LdaDay, MICE, G, e168, np_  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import Cfg, build, fuse_t, tens, zrow  # noqa: E402
from scripts.run_exp152_t2_identifiers import FOLD  # noqa: E402
from siclink.exp121_core.common import RUNS, exact_png, fold_ctx, kernel_t2  # noqa: E402
from siclink.exp121_core.metric import DEV, Metric  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

SH5, SH7, WID = [-2, -1, 0, 1, 2], [-3, -2, -1, 0, 1, 2, 3], [-1, 0, 1]
VARIANTS = {f"k{k}w0": (k, 0) for k in SH7}
VARIANTS.update({f"k{k}w{w}": (k, w) for k in SH5 for w in (-1, 1)})


def W(names, centre=None):
    return {n: (2.0 if n == centre else 1.0) for n in names}


ARMS = {"ctrl": W([f"k{k}w0" for k in SH5]),
        "tta_shift7": W([f"k{k}w0" for k in SH7]),
        "tta_grid15": W([f"k{k}w{w}" for k in SH5 for w in WID]),
        "tta_shift5_c2": W([f"k{k}w0" for k in SH5], "k0w0"),
        "tta_grid15_c2": W([f"k{k}w{w}" for k in SH5 for w in WID], "k0w0")}
NEW = [a for a in ARMS if a != "ctrl"]
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))
OUT = RUNS / "exp195b_t2_wide_tta" / f"f{FOLD}"
EXP182_CONFIRM = p192.EXP182_CONFIRM


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e195b] {msg}", flush=True)


_T192 = p192.transform          # the original, kept before Builder.x10v patches p192.transform


def transform(raw, k, w):
    x = _T192(raw, "width", w) if w else raw.astype(np.float32)
    return _T192(x, "shift", k)


class Builder(p192.X10Builder):
    """X10Builder whose variants are (shift k, width w) pairs."""

    def x10v(self, s, k, w):
        saved = p192.transform
        p192.transform = lambda raw, kind, kk: transform(raw, k, w)
        try:
            return self.x10(s, "shift", 0)
        finally:
            p192.transform = saved

    def xsv(self, s, k, w):
        X = [self.X0[d] if d != s else self.x10v(s, k, w) for d in range(4)]
        sd = [x.std((0, 1)) for x in X]
        return [tens((x / np.maximum(q, 1e-6) * self.ref).astype(np.float32)) for x, q in zip(X, sd)]

    def countsv(self, s, k, w):
        return [(self.raw[d] if d != s else transform(self.raw[d], k, w)).sum(-1).astype(np.float32) for d in range(4)]


def decode_arms(Ls, U):
    out = {}
    for arm, wts in ARMS.items():
        tot = sum(wts.values())
        L = sum(wts[n] * Ls[n] for n in wts) / tot
        out[arm] = e168.mbr(L.astype(np.float32), U)[1]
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
    e192 = json.loads((RUNS / "exp192_t2_window_tta" / f"f{FOLD}" / "REPORT.json").read_text())
    ref192 = {m: e192["outer"]["per_arm"][f"tta_shift5|{m}"]["ocf"] for m in MICE}
    rep = {"experiment": "EXP195B_T2_WIDE_TTA", "tag": "TRANSDUCTIVE", "fold": FOLD,
           "arms": {a: list(w.items()) for a, w in ARMS.items()}, "variants": VARIANTS, "ALLOW_KAGGLE_SUBMIT": False}
    truth = np.arange(G)
    score, hit = {}, {}
    builders = {}
    for m in MICE:
        xb = builders[m] = Builder(m, ctx)
        for v in range(3):
            src = [d for d in range(3) if d != v]
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            Ls = {}
            for name, (k, w) in VARIANTS.items():
                cfg = Cfg(xb.xsv(v, k, w), xb.uw[v], v, src, src, H)
                zl = cfg.lz()
                if name == "k0w0":
                    np.testing.assert_allclose(np_(zl), np_(C["ZLIN"][m][v]), atol=2e-3)
                L_ship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], zl, G1, G2).detach().cpu().numpy().astype(np.float32)
                day = e168.Day(xb.countsv(v, k, w), src, v, kernel)
                Ls[name] = p192.final_L(day, L_ship, L_base, LdaDay(cfg, kernel), U)
            for arm, p in decode_arms(Ls, U).items():
                score[(arm, m, v)] = float(exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS).mean())
                hit[(arm, m, v)] = float((p == truth).mean())
            log(f"inner {m} v{v}: " + " ".join(f"{a} {score[(a, m, v)]:.3f}/hit {100 * hit[(a, m, v)]:.2f}%" for a in ARMS))
    gain = {a: {m: float(np.mean([score[(a, m, v)] - score[("ctrl", m, v)] for v in range(3)])) for m in MICE} for a in ARMS}
    pooled = {a: float(np.mean(list(gain[a].values()))) for a in ARMS}
    sel = max(NEW, key=lambda a: (min(gain[a].values()), pooled[a]))
    advance = pooled[sel] > 0 and min(gain[sel].values()) >= 0
    rep["inner"] = dict(scores={f"{a}|{m}|v{v}": x for (a, m, v), x in score.items()},
                        hit={f"{a}|{m}|v{v}": x for (a, m, v), x in hit.items()},
                        gain_vs_ctrl_per_mouse=gain, gain_vs_ctrl_pooled=pooled, selected=sel, advance=advance)
    log("inner gains vs ctrl: " + "; ".join(f"{a} {pooled[a]:+.3f} {gain[a]}" for a in NEW))
    log(f"inner selected {sel} (maxmin) advance={advance}")

    outer, vec = {}, {a: [] for a in ARMS}
    for m in MICE:
        xb = builders[m]
        L_base = C["LB"][m].astype(np.float32)
        nets = []
        for seed in r122.SEEDS:
            net = Metric(xb.X0[0].shape[-1] // 10, p_unit=r122.HP["p_unit"], gain_sd=r122.HP["gain_sd"],
                         width=r122.HP["width"], p_res=r122.HP["p_res"]).to(DEV)
            net.load_state_dict(torch.load(r122.CACHE / f"outer_{m}_s{seed}.pt", map_location="cpu",
                                           weights_only=False)["state"])
            nets.append(net.eval())
        Ls = {}
        for name, (k, w) in VARIANTS.items():
            ct = Cfg(xb.xsv(3, k, w), xb.uw[3], 3, [0, 1, 2], [0, 1, 2], H)
            with torch.no_grad():
                ZO = zrow(torch.stack([r122.resid(n, ct, ink) for n in nets]).mean(0)).cpu().numpy()
            ZL = ct.lz().cpu().numpy()
            if name == "k0w0":
                np.testing.assert_allclose(ZL, np.asarray(C["ZL"][m]), atol=2e-3)
                np.testing.assert_allclose(ZO, np.asarray(C["ZO"][m]), atol=2e-3)
            L_ship = fuse_np(C["LB"][m], ZO, ZL, G1, G2)
            day = e168.Day(xb.countsv(3, k, w), [0, 1, 2], 3, kernel)
            Ls[name] = p192.final_L(day, L_ship, L_base, LdaDay(ct, kernel), U)
            outer[f"variant_hit|{name}|{m}"] = float((e168.mbr(Ls[name], U)[1] == truth).mean())
        k0 = e168.mbr(Ls["k0w0"], U)[1]
        s0 = float(exact_png(ids[k0], ids, pix, memo, n_workers=N_WORKERS).mean())
        assert abs(s0 - EXP182_CONFIRM[FOLD][m]) < 1e-3, (m, s0)
        for arm, p in decode_arms(Ls, U).items():
            s = exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS)
            vec[arm].append(np.asarray(s, np.float64))
            outer[f"{arm}|{m}"] = dict(ocf=float(s.mean()), hit=float((p == truth).mean()))
        assert abs(outer[f"ctrl|{m}"]["ocf"] - ref192[m]) < 1e-3, (m, outer[f"ctrl|{m}"]["ocf"], ref192[m])
        log(f"outer {m}: " + " ".join(f"{a} {outer[f'{a}|{m}']['ocf']:.4f}/hit {100 * outer[f'{a}|{m}']['hit']:.2f}%" for a in ARMS))
    ctrl = np.concatenate(vec["ctrl"])
    rep["outer"] = dict(per_arm=outer, vs_ctrl={})
    for a in NEW:
        d = {m: outer[f"{a}|{m}"]["ocf"] - outer[f"ctrl|{m}"]["ocf"] for m in MICE}
        rep["outer"]["vs_ctrl"][a] = dict(per_mouse=d, pooled=float(np.mean(list(d.values()))),
                                          **paired_sample_bootstrap_z(np.concatenate(vec[a]), ctrl, seed=195 + FOLD))
    r = rep["outer"]["vs_ctrl"][sel]
    rep["selected"] = sel
    rep["verdict"] = ("KILL_INNER" if not advance else
                      "OUTER_POS" if r["pooled"] > 0 and min(r["per_mouse"].values()) >= -0.5 else "KILL_OUTER")
    rep["wall_s"] = time.time() - t0
    (OUT / "REPORT.json").write_text(json.dumps(rep, indent=2, default=float))
    np.savez_compressed(OUT / "outer_per_sample.npz", **{f"{a}_{m}": vec[a][i] for a in ARMS for i, m in enumerate(MICE)})
    log("outer vs ctrl: " + "; ".join(f"{a} {v['pooled']:+.4f} z {v.get('z', 0):.2f}" for a, v in rep["outer"]["vs_ctrl"].items()))
    log(f"verdict {rep['verdict']} selected {sel} ({rep['wall_s'] / 60:.1f} min)")


if __name__ == "__main__":
    main()
