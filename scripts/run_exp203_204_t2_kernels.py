"""EXP203 (per-mouse RF-coverage weighting) + EXP204 (acuity-matched templates) on T2, on top of live EXP192.

Motivation: host note "[Official] Experimental Setup and Visual Stimulus Paradigm" (2026-12-11):
  * a fixed mouse-specific mapping puts the 64x64 canvas on each mouse's receptive fields; coverage is
    non-uniform (e.g. weak upper edge in mice2)                                              -> EXP203
  * mouse acuity ~0.4-0.6 cycles/degree (low-resolution encoding)                             -> EXP204
Both act through the glyph image kernel (rich_features -> RBF; recipe asserted to reproduce the cached
kernel_t2 bit-exactly). The kernel is swapped in every view that EXP192 recomputes from raw:
  - LDA view (Cfg KRR templates P = H(M) -> lz), EXP182 LdaDay self-training,
  - EXP168 Day self-training (KRR source rates, reliability, rate refits).
Frozen with the original kernel (as shipped): L_base (LIN / LB) and the metric view (ZIN frozen; the outer
metric nets were trained on the original templates, so they keep the original-H Cfg).
Arms:
  EXP204 family: blur{1,2,3}  glyph images Gaussian-blurred (sigma px) before rich_features
  EXP203 family: rf{25,50}    glyph images multiplied by a per-mouse canvas sensitivity map
                              w = floor + (1 - floor) * R2map, R2map = per-pixel 2-fold CV ridge R^2 from the cell's
                              SOURCE-day glyph-mean responses to the 16x16 glyph (upsampled, smoothed sigma 2, max-scaled)
Outputs remain the crisp glyphs (decode over the same bank; utility U unchanged -- OCF is canvas-uniform).
Protocol: inner cells (mouse x source day v, EXP121 inner models) and outer cells (held-out day) per fold;
inner maxmin selection within each family, outer one read, rule 1 pooled over f0+f1 per family.
Usage: FOLD=0 python scripts/run_exp203_204_t2_kernels.py ; then STAGE=gate FOLDS=0,1 ...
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

STAGE = os.environ.get("STAGE", "run")
SHIFTS = [-2, -1, 0, 1, 2]
FAMILIES = {"EXP204": ["blur1", "blur2", "blur3"], "EXP203": ["rf25", "rf50"]}
ONLY = os.environ.get("ONLY", "")          # e.g. ONLY=EXP203 -> run ctrl + that family only (v2 RF map)
if ONLY:
    FAMILIES = {ONLY: FAMILIES[ONLY]}
ARMS = ["ctrl"] + [a for v in FAMILIES.values() for a in v]
OUT_NAME = "exp203_204_t2_kernels" + (f"_{ONLY.lower()}_v2" if ONLY else "")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e203] {msg}", flush=True)


def rf_map(counts_src, glyph01):
    """Per-pixel 2-fold CV ridge R^2 of the 16x16 glyph from source-day glyph-mean responses -> (64, 64) in [0, 1]."""
    from scipy.ndimage import gaussian_filter, zoom
    X = np.sqrt(np.mean([c.mean(1) for c in counts_src], 0)).astype(np.float64)          # (G, U)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Y = glyph01.reshape(len(glyph01), 16, 4, 16, 4).mean((2, 4)).reshape(len(glyph01), -1)
    var = Y.var(0)
    Y = Y - Y.mean(0)
    idx = np.random.default_rng(203).permutation(len(X))
    halves = (idx[: len(X) // 2], idx[len(X) // 2:])
    sse = np.zeros(Y.shape[1])
    for tr, te in (halves, halves[::-1]):
        lam = 10.0 * len(tr)
        W = np.linalg.solve(X[tr].T @ X[tr] + lam * np.eye(X.shape[1]), X[tr].T @ Y[tr])
        sse += ((Y[te] - X[te] @ W) ** 2).sum(0)
    # pixels that are (near) constant over the glyph bank carry no information: R^2 := 0 there (v1 bug: 0/0 -> 1)
    r2 = np.where(var > 1e-3, np.clip(1 - sse / np.maximum((Y ** 2).sum(0), 1e-9), 0, None), 0.0).reshape(16, 16)
    m = gaussian_filter(zoom(r2, 4, order=1), 2)
    scale = np.percentile(m[zoom(var.reshape(16, 16), 4, order=0) > 1e-3], 99)
    return np.clip(m / max(scale, 1e-9), 0, 1), r2


def make_kernel_from(img01, n_seen):
    from scripts.run_exp32_overnight import make_kernel, rich_features
    return make_kernel(rich_features(img01.astype("f")), np.arange(n_seen), np.arange(n_seen, len(img01)))


def run():
    import torch
    from scipy.ndimage import gaussian_filter
    import scripts.run_exp192_t2_window_tta as p192
    import scripts.run_exp122_t2_crossday as r122
    from scripts.run_exp182_t2_lda_self_train import LdaDay, LIVE, MICE, G, e168, np_
    from scripts.exp32_gaussian import add_evidence
    from scripts.run_exp122b_lda_fusion import fuse_np
    from scripts.run_exp151_t2_ridge_identifier import Cfg, build, fuse_t, tens, zrow
    from scripts.run_exp152_t2_identifiers import FOLD
    from siclink.exp121_core.common import MASTER, RUNS, exact_png, fold_ctx, kernel_t2, make_memo
    from siclink.exp121_core.metric import DEV, Metric

    t0 = time.time()
    C = build()
    ids, pix = C["ids"], C["pix"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    unseen = ctx["unseen"]
    allp = np.concatenate([pix[ids], pix[unseen]]).astype(np.float32) / 255
    k0 = kernel_t2(FOLD)
    kc = make_kernel_from(allp, G)
    np.testing.assert_array_equal(kc["K_tt"], k0["K_tt"])
    H0 = tens((k0["K_tt"] @ k0["K_inv"]).astype(np.float32))
    shared = {"ctrl": k0, **{f"blur{s}": make_kernel_from(gaussian_filter(allp, (0, s, s)), G) for s in (1, 2, 3)
                             if f"blur{s}" in ARMS}}
    log(f"f{FOLD} kernels built ({time.time() - t0:.0f}s)")
    inkt = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    inkt -= inkt.mean(0)
    inkt = tens(16 * inkt / np.maximum(np.linalg.norm(inkt, axis=1, keepdims=True), 1e-8))
    memo = make_memo(f"t2_f{FOLD}_run2b", [MASTER / f"memo_t2_f{FOLD}_run2.npz"])
    ref = json.loads((RUNS / "exp192_t2_window_tta" / f"f{FOLD}" / "REPORT.json").read_text())
    ref = {**{k.split("|", 1)[1]: v for k, v in ref["inner"]["scores"].items() if k.startswith("tta_shift5|")},
           **{f"outer|{m}": ref["outer"]["per_arm"][f"tta_shift5|{m}"]["ocf"] for m in MICE}}
    out = RUNS / OUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    rep = dict(fold=FOLD, arms=ARMS, families=FAMILIES, cells={}, rf_r2={}, ALLOW_KAGGLE_SUBMIT=False)
    vec = {}

    def kernels_for(xb, src, cell):
        cnt = xb.counts(src[0], "shift", 0)
        mp, r2 = rf_map([cnt[d] for d in src], allp[:G])
        rep["rf_r2"][cell] = np.round(100 * r2, 1).tolist()
        ks = {a: k for a, k in shared.items() if a in ARMS}
        for fl in (25, 50):
            w = fl / 100 + (1 - fl / 100) * mp
            ks[f"rf{fl}"] = make_kernel_from(allp * w[None], G)
        return ks

    def final_L(day, L_ship, L_base, lday):
        L_live = e168.selftrain_L(day, L_ship, L_base, U, *LIVE[1:])
        P0, pred0 = e168.mbr(L_live, U)
        rows, labels = e168.pseudo(P0, pred0, p192.RHO)
        return L_live + p192.ALPHA * add_evidence(L_base, lday.z_st(rows, labels, p192.KAP), None)

    def score(cell, Ls):
        res = {}
        for a in ARMS:
            pred = e168.mbr(np.mean([Ls[a][k] for k in SHIFTS], 0).astype(np.float32), U)[1]
            s = np.asarray(exact_png(ids[pred], ids, pix, memo, n_workers=3), np.float64)
            vec[(cell, a)] = s
            res[a] = dict(ocf=float(s.mean()), hit=float((pred == np.arange(G)).mean()))
        if cell in ref:
            assert abs(res["ctrl"]["ocf"] - ref[cell]) < 1e-3, (cell, res["ctrl"]["ocf"], ref[cell])
        rep["cells"][cell] = res
        log(f"f{FOLD} {cell}: ctrl {res['ctrl']['ocf']:.3f}/{100 * res['ctrl']['hit']:.2f}% | " +
            " ".join(f"{a} {res[a]['ocf'] - res['ctrl']['ocf']:+.3f}/{100 * res[a]['hit']:.2f}%" for a in ARMS[1:])
            + f" ({(time.time() - t0) / 60:.1f} min)")

    for m in MICE:
        xb = p192.X10Builder(m, ctx)
        for v in range(3):
            src = [d for d in range(3) if d != v]
            cell = f"{m}|v{v}"
            ks = kernels_for(xb, src, cell)
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            Ls = {a: {} for a in ARMS}
            for k in SHIFTS:
                X = xb.xs(v, "shift", k)
                counts = xb.counts(v, "shift", k)
                for a in ARMS:
                    K = ks[a]
                    H = H0 if a == "ctrl" else tens((K["K_tt"] @ K["K_inv"]).astype(np.float32))
                    cfg = Cfg(X, xb.uw[v], v, src, src, H)
                    zl = cfg.lz()
                    if a == "ctrl" and k == 0:
                        np.testing.assert_allclose(np_(zl), np_(C["ZLIN"][m][v]), atol=2e-3)
                    L_ship = fuse_t(C["LIN"][m][v], C["ZIN"][m][v], zl, e168.G1, e168.G2).detach().cpu().numpy().astype(np.float32)
                    Ls[a][k] = final_L(e168.Day(counts, src, v, K), L_ship, L_base, LdaDay(cfg, K))
            score(cell, Ls)
        # outer
        cell = f"outer|{m}"
        ks = kernels_for(xb, [0, 1, 2], cell)
        nets = []
        for seed in r122.SEEDS:
            net = Metric(xb.X0[0].shape[-1] // 10, p_unit=r122.HP["p_unit"], gain_sd=r122.HP["gain_sd"],
                         width=r122.HP["width"], p_res=r122.HP["p_res"]).to(DEV)
            net.load_state_dict(torch.load(r122.CACHE / f"outer_{m}_s{seed}.pt", map_location="cpu", weights_only=False)["state"])
            nets.append(net.eval())
        L_base = C["LB"][m].astype(np.float32)
        Ls = {a: {} for a in ARMS}
        for k in SHIFTS:
            X = xb.xs(3, "shift", k)
            counts = xb.counts(3, "shift", k)
            ct0 = Cfg(X, xb.uw[3], 3, [0, 1, 2], [0, 1, 2], H0)
            with torch.no_grad():
                ZO = zrow(torch.stack([r122.resid(n, ct0, inkt) for n in nets]).mean(0)).cpu().numpy()
            if k == 0:
                np.testing.assert_allclose(ZO, np.asarray(C["ZO"][m]), atol=2e-3)
            for a in ARMS:
                K = ks[a]
                ct = ct0 if a == "ctrl" else Cfg(X, xb.uw[3], 3, [0, 1, 2], [0, 1, 2],
                                                 tens((K["K_tt"] @ K["K_inv"]).astype(np.float32)))
                ZL = ct.lz().cpu().numpy()
                L_ship = fuse_np(C["LB"][m], ZO, ZL, e168.G1, e168.G2)
                Ls[a][k] = final_L(e168.Day(counts, [0, 1, 2], 3, K), L_ship, L_base, LdaDay(ct, K))
        score(cell, Ls)
    np.savez_compressed(out / f"per_sample_f{FOLD}.npz", **{f"{c}__{a}": v for (c, a), v in vec.items()})
    rep["wall_min"] = round((time.time() - t0) / 60, 1)
    (out / f"REPORT_f{FOLD}.json").write_text(json.dumps(rep, indent=1))
    log(f"f{FOLD} done ({rep['wall_min']} min)")


def gate():
    from siclink.paired_gate import paired_sample_bootstrap_z
    folds = [int(x) for x in os.environ.get("FOLDS", "0,1").split(",")]
    out = ROOT / "runs" / OUT_NAME
    R = {f: json.loads((out / f"REPORT_f{f}.json").read_text()) for f in folds}
    V = {f: np.load(out / f"per_sample_f{f}.npz") for f in folds}
    MICE = ("mice1", "mice2")
    res = {}
    for fam, arms in FAMILIES.items():
        fr = {"folds": {}}
        for f in folds:
            c = R[f]["cells"]
            gain = {a: {m: float(np.mean([c[f"{m}|v{v}"][a]["ocf"] - c[f"{m}|v{v}"]["ctrl"]["ocf"] for v in range(3)]))
                        for m in MICE} for a in arms}
            sel = max(arms, key=lambda a: (min(gain[a].values()), np.mean(list(gain[a].values()))))
            adv = np.mean(list(gain[sel].values())) > 0 and min(gain[sel].values()) >= 0
            outer = {a: {m: c[f"outer|{m}"][a]["ocf"] - c[f"outer|{m}"]["ctrl"]["ocf"] for m in MICE} for a in arms}
            fr["folds"][f] = dict(inner_gain=gain, selected=sel, advance=bool(adv), outer=outer)
            log(f"{fam} f{f}: inner {gain} -> {sel} advance={adv}; outer {outer}")
        cand = np.concatenate([V[f][f"outer|{m}__{fr['folds'][f]['selected']}"] for f in folds for m in MICE])
        ctrl = np.concatenate([V[f][f"outer|{m}__ctrl"] for f in folds for m in MICE])
        pz = paired_sample_bootstrap_z(cand, ctrl, seed=203)
        worst = min(fr["folds"][f]["outer"][fr["folds"][f]["selected"]][m] for f in folds for m in MICE)
        fold_pos = all(np.mean(list(fr["folds"][f]["outer"][fr["folds"][f]["selected"]].values())) > 0 for f in folds)
        fr["rule1"] = dict(pooled=float((cand - ctrl).mean()), z=pz.get("z"), worst=worst,
                           inner_ok=all(fr["folds"][f]["advance"] for f in folds), outer_ok=fold_pos)
        fr["rule1"]["pass"] = bool(fr["rule1"]["pooled"] > 0 and (pz.get("z") or 0) >= 1.5 and worst >= -0.5
                                   and fr["rule1"]["inner_ok"] and fold_pos)
        fr["fixed_arm_pooled"] = {}
        for a in arms:
            c2 = np.concatenate([V[f][f"outer|{m}__{a}"] for f in folds for m in MICE])
            fr["fixed_arm_pooled"][a] = dict(delta=float((c2 - ctrl).mean()), **paired_sample_bootstrap_z(c2, ctrl, seed=204))
        res[fam] = fr
        log(f"{fam} rule1 {fr['rule1']} fixed " + str({a: round(v['delta'], 3) for a, v in fr['fixed_arm_pooled'].items()}))
    (out / f"GATE_f{''.join(map(str, folds))}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    run() if STAGE == "run" else gate()
