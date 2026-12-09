"""EXP192 — T2 test-time averaging over response-window jitter, on top of the EXP182 stack.

Tag: TRANSDUCTIVE (target-day spikes only, label-free). Decode-side: no model is retrained.

For the TARGET day only, the raw 25 x 10 ms raster is transformed and every view that can be
recomputed from raw spikes is rebuilt with all source-fitted parameters frozen:
  * X10 features (exp121 build_x10 recipe: Y9 time-bank with the frozen profile / GEVP filters /
    mu, sd / sqrt-w; the 10th (B) feature is untouched), re-standardised as in EXP182 mouse_feats;
  * LDA view (Cfg.lz on the variant target day; A, P from source days unchanged);
  * EXP168 Poisson self-training counts (variant raster summed over time);
  * EXP182 LDA self-training (q from the variant day), fixed st_rho0.6_kap1.0_a0.5;
  * OUTER only: the EXP122 metric view ZO (5 cached outer nets, r122.resid on the variant Q).
Frozen (cached, cannot be recomputed from raw): L_base (LIN/LB) and the inner metric view ZIN.
Transforms: shift k bins (zero fill), k in -2..2; width w in {-1,+1}: linear time stretch of the
raster by (25+w)/25 about bin 0. Arms average the final EXP182 logits over variants, then the
shipped MBR decode (e168.mbr: Sinkhorn posterior at tau*, utility argmax):
  ctrl (k=0 only == EXP182), tta_shift3 (k -1,0,1), tta_shift5 (k -2..2), tta_width (w -1,0,+1).
Asserts: k=0 X10 equals the cached build_x10 features; ctrl outer equals the EXP182 confirm scores.

Protocol: INNER six mouse-day cells, maxmin selection over the three TTA arms vs ctrl (advance if
pooled > 0 and both mice >= 0); OUTER all arms read once (diagnostic), decision on the selected arm;
paired glyph bootstrap vs ctrl. Rule 1 pooled across folds in the report.

Usage (siclink-bci venv): FOLD=0 python scripts/run_exp192_t2_window_tta.py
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

import scripts.run_exp182_t2_lda_self_train as e182  # noqa: E402
import scripts.run_exp122_t2_crossday as r122  # noqa: E402
from scripts.run_exp182_t2_lda_self_train import LdaDay, LIVE, MICE, G, e168, np_  # noqa: E402
from scripts.exp32_gaussian import add_evidence  # noqa: E402
from scripts.run_exp122b_lda_fusion import fuse_np  # noqa: E402
from scripts.run_exp151_t2_ridge_identifier import Cfg, build, fuse_t, tens, zrow  # noqa: E402
from scripts.run_exp152_t2_identifiers import FOLD  # noqa: E402
from siclink.exp112_aligned9u_twin.features import build_bank_Y9, raw_Y9_unscaled, standardize_flat, _corr_cols  # noqa: E402
from siclink.exp121_core.common import RUNS, build_x10, exact_png, fold_ctx, kernel_t2, load_train  # noqa: E402
from siclink.exp121_core.metric import DEV, Metric  # noqa: E402
from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead  # noqa: E402
from siclink.paired_gate import paired_sample_bootstrap_z  # noqa: E402

RHO, KAP, ALPHA = 0.6, 1.0, 0.5
VARIANTS = {"k0": ("shift", 0), "k-1": ("shift", -1), "k1": ("shift", 1), "k-2": ("shift", -2), "k2": ("shift", 2),
            "w-1": ("width", -1), "w1": ("width", 1)}
ARMS = {"ctrl": ["k0"], "tta_shift3": ["k-1", "k0", "k1"], "tta_shift5": ["k-2", "k-1", "k0", "k1", "k2"],
        "tta_width": ["w-1", "k0", "w1"]}
NEW = [a for a in ARMS if a != "ctrl"]
FIT_REPS = [0, 1, 2, 3]
N_WORKERS = int(os.environ.get("N_WORKERS", "3"))
OUT = RUNS / "exp192_t2_window_tta" / f"f{FOLD}"
EXP182_CONFIRM = {0: {"mice1": 47.8682, "mice2": 34.1374}, 1: {"mice1": 30.9865, "mice2": 37.7273}}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e192] {msg}", flush=True)


def transform(raw, kind, k):
    x = raw.astype(np.float32)
    if kind == "shift":
        if k == 0:
            return x
        out = np.zeros_like(x)
        if k > 0:
            out[..., k:] = x[..., :-k]
        else:
            out[..., :k] = x[..., -k:]
        return out
    f = (25 + k) / 25.0                         # stretch about bin 0, count-preserving per bin
    src = np.arange(25) / f
    lo = np.clip(np.floor(src).astype(int), 0, 24)
    hi = np.clip(lo + 1, 0, 24)
    t = (src - lo)[None, None, None]
    return ((1 - t) * x[..., lo] + t * x[..., hi]) / f


class X10Builder:
    """exp121 build_x10 with frozen bank parameters; variant raster for one session at a time."""

    def __init__(self, mouse, ctx):
        self.sess = [*ctx["train_sessions"], ctx["heldout_session"]]
        ids = ctx["ids"]
        XB = [load_train(mouse, s) for s in self.sess]
        self.raw = [a[0][ids] for a in XB]
        B = [a[1][ids].astype(np.float32) for a in XB]
        self.bank = build_bank_Y9([r.astype(np.float32) for r in self.raw], [0, 1, 2], FIT_REPS)
        U = self.bank["U"]
        self.sw = self.bank["sqrt_w"].reshape(1, 1, U, 9).astype(np.float32)
        bz = [2 * np.sqrt(b + 0.375) for b in B]
        fit = np.concatenate([bz[s][:, FIT_REPS] for s in range(3)], 1)
        mu, sd = fit.mean((0, 1)), np.maximum(fit.std((0, 1)), 0.05)
        h = fit.shape[1] // 2
        zf = (fit - mu) / sd
        r_b = np.clip(_corr_cols(zf[:, :h].mean(1), zf[:, h:].mean(1)), 0.0, 1.0)
        swb = (np.clip(r_b, 0.01, 1.0) ** 0.375).astype(np.float32)
        self.bpart = [((bz[s] - mu) / sd if s < 3 else
                       (bz[s] - bz[s].mean((0, 1))) / np.maximum(bz[s].std((0, 1)), 0.05)) * swb for s in range(4)]
        X0, _ = build_x10(mouse, ctx, FIT_REPS, "r0123")
        self.X0 = [x.reshape(G, 4, -1) for x in X0]
        sd = [x.std((0, 1)) for x in self.X0]
        self.ref = np.mean(sd[:3], 0)
        self.uw = [unit_w_dead(split_half_reliability(r.astype(np.float32)), 0.25) for r in self.raw]
        np.testing.assert_allclose(self.x10(3, "shift", 0), self.X0[3], atol=2e-3)   # k=0 == cached features

    def x10(self, s, kind, k):
        U = self.bank["U"]
        Yu = raw_Y9_unscaled(transform(self.raw[s], kind, k), self.bank["profile"], self.bank["filt"])
        flat = Yu.reshape(G, 4, U * 9)
        if s < 3:
            Yn, _, _ = standardize_flat(flat, mu=self.bank["mu"], sd=self.bank["sd"])
        else:
            Yn, _, _ = standardize_flat(flat, noise_correct=True, fit_R=len(FIT_REPS))
        x = np.concatenate([Yn.reshape(G, 4, U, 9) * self.sw, self.bpart[s][..., None]], -1).astype(np.float32)
        x = x - (x[:, FIT_REPS].mean((0, 1)) if s < 3 else x.mean((0, 1)))
        return x.reshape(G, 4, -1)

    def xs(self, s, kind, k):
        """EXP182 mouse_feats standardisation for every session; session s replaced by its variant."""
        X = [self.X0[d] if d != s else self.x10(s, kind, k) for d in range(4)]
        sd = [x.std((0, 1)) for x in X]
        return [tens((x / np.maximum(q, 1e-6) * self.ref).astype(np.float32)) for x, q in zip(X, sd)]

    def counts(self, s, kind, k):
        return [(self.raw[d] if d != s else transform(self.raw[d], kind, k)).sum(-1).astype(np.float32)
                for d in range(4)]


def final_L(day, L_ship, L_base, lday, U):
    L_live = e168.selftrain_L(day, L_ship, L_base, U, *LIVE[1:])
    P0, pred0 = e168.mbr(L_live, U)
    rows, labels = e168.pseudo(P0, pred0, RHO)
    return L_live + ALPHA * add_evidence(L_base, lday.z_st(rows, labels, KAP), None)


def decode_arms(Ls, U):
    out = {}
    for arm, vs in ARMS.items():
        _, p = e168.mbr(np.mean([Ls[v] for v in vs], 0).astype(np.float32), U)
        out[arm] = p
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
    rep = {"experiment": "EXP192_T2_WINDOW_TTA", "tag": "TRANSDUCTIVE", "fold": FOLD, "arms": ARMS,
           "variants": VARIANTS, "ALLOW_KAGGLE_SUBMIT": False}
    truth = np.arange(G)
    score, hit, vhit = {}, {}, {}
    builders = {}
    for m in MICE:
        xb = builders[m] = X10Builder(m, ctx)
        for v in range(3):
            src = [d for d in range(3) if d != v]
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            Ls = {}
            for name, (kind, k) in VARIANTS.items():
                Xs = xb.xs(v, kind, k)
                cfg = Cfg(Xs, xb.uw[v], v, src, src, H)
                zl = cfg.lz()
                if name == "k0":
                    np.testing.assert_allclose(np_(zl), np_(C["ZLIN"][m][v]), atol=2e-3)
                L_ship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], zl, G1, G2).detach().cpu().numpy().astype(np.float32)
                day = e168.Day(xb.counts(v, kind, k), src, v, kernel)
                Ls[name] = final_L(day, L_ship, L_base, LdaDay(cfg, kernel), U)
                vhit[(name, m, v)] = float((e168.mbr(Ls[name], U)[1] == truth).mean())
            for arm, p in decode_arms(Ls, U).items():
                score[(arm, m, v)] = float(exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS).mean())
                hit[(arm, m, v)] = float((p == truth).mean())
            log(f"inner {m} v{v}: " + " ".join(f"{a} {score[(a, m, v)]:.3f}/hit {100 * hit[(a, m, v)]:.2f}%" for a in ARMS)
                + " | single-variant hit " + " ".join(f"{n} {100 * vhit[(n, m, v)]:.2f}" for n in VARIANTS))
    gain = {a: {m: float(np.mean([score[(a, m, v)] - score[("ctrl", m, v)] for v in range(3)])) for m in MICE} for a in ARMS}
    pooled = {a: float(np.mean(list(gain[a].values()))) for a in ARMS}
    sel = max(NEW, key=lambda a: (min(gain[a].values()), pooled[a]))
    advance = pooled[sel] > 0 and min(gain[sel].values()) >= 0
    rep["inner"] = dict(scores={f"{a}|{m}|v{v}": x for (a, m, v), x in score.items()},
                        hit={f"{a}|{m}|v{v}": x for (a, m, v), x in hit.items()},
                        variant_hit={f"{a}|{m}|v{v}": x for (a, m, v), x in vhit.items()},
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
        for name, (kind, k) in VARIANTS.items():
            Xs = xb.xs(3, kind, k)
            ct = Cfg(Xs, xb.uw[3], 3, [0, 1, 2], [0, 1, 2], H)
            with torch.no_grad():
                ZO = zrow(torch.stack([r122.resid(n, ct, ink) for n in nets]).mean(0)).cpu().numpy()
            ZL = ct.lz().cpu().numpy()
            if name == "k0":
                np.testing.assert_allclose(ZL, np.asarray(C["ZL"][m]), atol=2e-3)
                np.testing.assert_allclose(ZO, np.asarray(C["ZO"][m]), atol=2e-3)
            L_ship = fuse_np(C["LB"][m], ZO, ZL, G1, G2)
            day = e168.Day(xb.counts(3, kind, k), [0, 1, 2], 3, kernel)
            Ls[name] = final_L(day, L_ship, L_base, LdaDay(ct, kernel), U)
            outer[f"variant_hit|{name}|{m}"] = float((e168.mbr(Ls[name], U)[1] == truth).mean())
        for arm, p in decode_arms(Ls, U).items():
            s = exact_png(ids[p], ids, pix, memo, n_workers=N_WORKERS)
            vec[arm].append(np.asarray(s, np.float64))
            outer[f"{arm}|{m}"] = dict(ocf=float(s.mean()), hit=float((p == truth).mean()))
        assert abs(outer[f"ctrl|{m}"]["ocf"] - EXP182_CONFIRM[FOLD][m]) < 1e-3, (m, outer[f"ctrl|{m}"]["ocf"])
        log(f"outer {m}: " + " ".join(f"{a} {outer[f'{a}|{m}']['ocf']:.4f}/hit {100 * outer[f'{a}|{m}']['hit']:.2f}%" for a in ARMS)
            + " | single-variant hit " + " ".join(f"{n} {100 * outer[f'variant_hit|{n}|{m}']:.2f}" for n in VARIANTS))
    ctrl = np.concatenate(vec["ctrl"])
    rep["outer"] = dict(per_arm=outer, vs_ctrl={})
    for a in NEW:
        d = {m: outer[f"{a}|{m}"]["ocf"] - outer[f"ctrl|{m}"]["ocf"] for m in MICE}
        rep["outer"]["vs_ctrl"][a] = dict(per_mouse=d, pooled=float(np.mean(list(d.values()))),
                                          **paired_sample_bootstrap_z(np.concatenate(vec[a]), ctrl, seed=192 + FOLD))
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
