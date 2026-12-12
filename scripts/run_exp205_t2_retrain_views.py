"""EXP205 — retrain the T2 metric view nets on the new glyph views (fair test of EXP203 / EXP204).

EXP203/204 swapped the glyph kernel only in the views EXP192 recomputes (LDA view, self-training) while the metric
nets kept the crisp templates; the outer metric view then conflicted with the changed views. Here every view shares
the arm's glyph view: kernel K (-> KRR templates P = H M used by the metric net, the LDA view and both self-training
steps) AND the metric net's glyph input `ink` (16x16 glyph) are both built from the transformed glyphs, and the
metric nets are retrained with the exact EXP122 recipe (HP, epochs E* locked by EXP122 inner LODO, neighbour
targets from the OCF utility, 5 seeds).

Arms (glyph view):
  crisp5  crisp glyphs, nets retrained (5 seeds) -- matched-budget reference for the INNER cells (the shipped inner
          metric view is the single-seed EXP122 inner net); at OUTER crisp5 == shipped (asserted).
  blur2   Gaussian blur sigma 2 px (EXP204)
  rf50    RF decodability map, floor 0.5 (EXP203 v2 corrected map; per cell, from that cell's SOURCE days only)
  blur2rf50  both (optional arm; on if ARMS_EXTRA=1)
Inner cells (mouse x val day v; sources = the other two training days): inner nets trained as EXP122 (cfgs a<-b,
b<-a, seeds 100+v+1000*s), ZIN = zrow(mean resid over 5 seeds). Outer: as EXP122 outer (3-day LODO cfgs, seeds 0..4).
Pipeline per arm: EXP122B fuse(L_base frozen, Z_metric, LDA z) -> EXP168 self-train -> EXP182 LDA self-train ->
EXP192 5-shift TTA -> shipped decode. Control = shipped EXP192 (asserted per cell).
Protocol: inner maxmin selection vs crisp5 (matched) among {blur2, rf50[, blur2rf50]}; also logged vs shipped ctrl;
outer read f0/f1; rule 1 (pooled vs shipped EXP192). Pre-registered f2/f3 confirm only if it passes.
Logs exact-hit rate per arm and metric-net train loss (first/last) per arm vs crisp.
Usage: FOLD=0 python scripts/run_exp205_t2_retrain_views.py ; then STAGE=gate FOLDS=0,1 ...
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
NEW = ["blur2", "rf50"] + (["blur2rf50"] if os.environ.get("ARMS_EXTRA", "0") == "1" else [])
ARMS = ["ctrl", "crisp5"] + NEW
if os.environ.get("ARMS_ONLY"):
    ARMS = os.environ["ARMS_ONLY"].split(",")
ONLY_CELLS = os.environ.get("ONLY_CELLS", "")      # debug: e.g. "outer|mice2"
N_SEEDS = 5
OUT_NAME = "exp205_t2_retrain_views"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|e205] {msg}", flush=True)


def run():
    import torch
    from scipy.ndimage import gaussian_filter
    import scripts.run_exp192_t2_window_tta as p192
    import scripts.run_exp122_t2_crossday as r122
    from scripts.run_exp203_204_t2_kernels import make_kernel_from, rf_map
    from scripts.run_exp182_t2_lda_self_train import LdaDay, LIVE, MICE, G, e168, np_
    from scripts.exp32_gaussian import add_evidence
    from scripts.run_exp122b_lda_fusion import fuse_np
    from scripts.run_exp151_t2_ridge_identifier import Cfg, build, fuse_t, tens, zrow
    from scripts.run_exp152_t2_identifiers import FOLD
    from siclink.exp121_core.common import (MASTER, RUNS, build_x10, exact_png, fold_ctx, kernel_t2, load_train,
                                            make_memo, util_t2)
    from siclink.exp121_core.metric import DEV, Metric, neighbour_targets
    from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead

    t0 = time.time()
    torch.set_num_threads(4)
    C = build()
    ids, pix = C["ids"], C["pix"]
    U = np.asarray(C["U2"], np.float32)
    ctx = fold_ctx(FOLD)
    allp = np.concatenate([pix[ids], pix[ctx["unseen"]]]).astype(np.float32) / 255
    k0 = kernel_t2(FOLD)
    H0 = tens((k0["K_tt"] @ k0["K_inv"]).astype(np.float32))
    nb = neighbour_targets(util_t2(FOLD))
    memo = make_memo(f"t2_f{FOLD}_run2b", [MASTER / f"memo_t2_f{FOLD}_run2.npz"])
    ref = json.loads((RUNS / "exp192_t2_window_tta" / f"f{FOLD}" / "REPORT.json").read_text())
    ref = {**{k.split("|", 1)[1]: v for k, v in ref["inner"]["scores"].items() if k.startswith("tta_shift5|")},
           **{f"outer|{m}": ref["outer"]["per_arm"][f"tta_shift5|{m}"]["ocf"] for m in MICE}}
    out = RUNS / OUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    cache = ROOT / ".cache_tmp" / OUT_NAME / f"f{FOLD}"
    cache.mkdir(parents=True, exist_ok=True)
    rep = dict(fold=FOLD, arms=ARMS, cells={}, losses={}, ALLOW_KAGGLE_SUBMIT=False)
    vec = {}

    def ink_of(img01):
        ink = img01[:G].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
        ink -= ink.mean(0)
        return tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))

    # shipped ink: computed from the uint8 pixels exactly as EXP122/EXP192 (float64 block mean) -- bit-parity
    ink0 = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink0 -= ink0.mean(0)
    ink0 = tens(16 * ink0 / np.maximum(np.linalg.norm(ink0, axis=1, keepdims=True), 1e-8))
    blur = gaussian_filter(allp, (0, 2, 2))
    kblur = make_kernel_from(blur, G)

    def views(xb, src):
        """arm -> (kernel dict, H tensor, ink tensor) for a cell whose labelled days are `src`."""
        mp, _ = rf_map([xb.counts(src[0], "shift", 0)[d] for d in src], allp[:G])
        w = (0.5 + 0.5 * mp)[None]
        v = {"ctrl": (k0, allp), "crisp5": (k0, allp), "blur2": (kblur, blur), "rf50": (None, allp * w)}
        if "blur2rf50" in ARMS:
            v["blur2rf50"] = (None, blur * w)
        res = {}
        for a, (K, img) in v.items():
            K = K if K is not None else make_kernel_from(img, G)
            H = H0 if K is k0 else tens((K["K_tt"] @ K["K_inv"]).astype(np.float32))
            res[a] = (K, H, ink0 if img is allp else ink_of(img))
        return res

    def net_for(path, cfgs, Uu, seed, e_star, ink):
        net = Metric(Uu, p_unit=r122.HP["p_unit"], gain_sd=r122.HP["gain_sd"], width=r122.HP["width"],
                     p_res=r122.HP["p_res"]).to(DEV)
        if path.exists():
            b = torch.load(path, map_location="cpu", weights_only=False)
            net.load_state_dict(b["state"])
            return net.eval(), b["hist"]
        net, hist, _ = r122.train(cfgs, Uu, seed, e_star, ink, nb)
        assert hist[-1] < hist[0]
        torch.save(dict(state=net.state_dict(), hist=hist), path)
        return net.eval(), hist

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
        if os.environ.get("NO_ASSERT") == "1":
            log(f"DEBUG {cell} ctrl {res['ctrl']['ocf']:.4f} ref {ref[cell]:.4f}")
        else:
            assert abs(res["ctrl"]["ocf"] - ref[cell]) < 1e-3, (cell, res["ctrl"]["ocf"], ref[cell])
        rep["cells"][cell] = res
        log(f"f{FOLD} {cell}: ctrl {res['ctrl']['ocf']:.3f}/{100 * res['ctrl']['hit']:.2f}% | " +
            " ".join(f"{a} {res[a]['ocf'] - res['ctrl']['ocf']:+.3f}/{100 * res[a]['hit']:.2f}%" for a in ARMS[1:])
            + f" ({(time.time() - t0) / 60:.1f} min)")

    for m in MICE:
        if ONLY_CELLS and not any(c.endswith(m) or c.startswith(m) for c in ONLY_CELLS.split(",")):
            continue
        # ---- EXP122 training inputs
        X, _ = build_x10(m, ctx, [0, 1, 2, 3], "r0123")
        X = [x.reshape(G, 4, -1) for x in X]
        sd = [x.std((0, 1)) for x in X]
        sref = np.mean(sd[:3], 0)
        X = [tens((x / np.maximum(s, 1e-6) * sref).astype(np.float32)) for x, s in zip(X, sd)]
        Uu = X[0].shape[-1] // 10
        uw = [unit_w_dead(split_half_reliability(load_train(m, s)[0][ids].astype(np.float32)), 0.25)
              for s in [*ctx["train_sessions"], ctx["heldout_session"]]]
        e_star = torch.load(r122.CACHE / f"inner_{m}.pt", map_location="cpu", weights_only=False)["e_star"]
        xb = p192.X10Builder(m, ctx)
        # ---- inner cells
        for v in range(3):
            if ONLY_CELLS and f"{m}|v{v}" not in ONLY_CELLS.split(","):
                continue
            a_, b_ = [d for d in range(3) if d != v]
            src = [a_, b_]
            cell = f"{m}|v{v}"
            V = views(xb, src)
            Zin = {"ctrl": C["ZIN"][m][v]}
            for arm in ARMS[1:]:
                K, H, ink = V[arm]
                cfgs = [Cfg(X, uw[a_], a_, [b_], [a_, b_], H), Cfg(X, uw[b_], b_, [a_], [a_, b_], H)]
                cv = Cfg(X, uw[v], v, [a_, b_], [a_, b_], H)
                R, hl = [], []
                for s in range(N_SEEDS):
                    net, hist = net_for(cache / f"inner_{m}_v{v}_{arm}_s{s}.pt", cfgs, Uu, 100 + v + 1000 * s, e_star, ink)
                    hl.append([float(hist[0]), float(hist[-1])])
                    with torch.no_grad():
                        R.append(r122.resid(net, cv, ink))
                Zin[arm] = zrow(torch.stack(R).mean(0))
                rep["losses"][f"{cell}|{arm}"] = hl
            log(f"f{FOLD} {cell}: inner nets ready, loss last " + " ".join(
                f"{a} {np.mean([h[1] for h in rep['losses'][f'{cell}|{a}']]):.3f}" for a in ARMS[1:]))
            L_base = C["LIN"][m][v].detach().cpu().numpy().astype(np.float32)
            Ls = {a: {} for a in ARMS}
            for k in SHIFTS:
                Xs = xb.xs(v, "shift", k)
                counts = xb.counts(v, "shift", k)
                for arm in ARMS:
                    K, H, _ = V[arm]
                    cfg = Cfg(Xs, xb.uw[v], v, src, src, H)
                    zl = cfg.lz()
                    if arm == "ctrl" and k == 0:
                        np.testing.assert_allclose(np_(zl), np_(C["ZLIN"][m][v]), atol=2e-3)
                    L_ship = fuse_t(C["LIN"][m][v], Zin[arm], zl, e168.G1, e168.G2).detach().cpu().numpy().astype(np.float32)
                    Ls[arm][k] = final_L(e168.Day(counts, src, v, K), L_ship, L_base, LdaDay(cfg, K))
            score(cell, Ls)
        # ---- outer cell
        cell = f"outer|{m}"
        V = views(xb, [0, 1, 2])
        nets = {}
        for arm in ARMS:
            K, H, ink = V[arm]
            if arm in ("ctrl", "crisp5"):
                nets[arm] = [net_for(r122.CACHE / f"outer_{m}_s{s}.pt", None, Uu, s, e_star, ink0)[0] for s in range(5)]
                hs = [torch.load(r122.CACHE / f"outer_{m}_s{s}.pt", map_location="cpu", weights_only=False)["hist"] for s in range(5)]
                rep["losses"][f"{cell}|{arm}"] = [[float(h[0]), float(h[-1])] for h in hs]
                continue
            cfgs = [Cfg(X, uw[d], d, [s for s in range(3) if s != d], [0, 1, 2], H) for d in range(3)]
            assert all(3 not in c.sources and c.target != 3 for c in cfgs)
            nl, hl = [], []
            for s in range(N_SEEDS):
                net, hist = net_for(cache / f"outer_{m}_{arm}_s{s}.pt", cfgs, Uu, s, e_star, ink)
                nl.append(net)
                hl.append([float(hist[0]), float(hist[-1])])
            nets[arm] = nl
            rep["losses"][f"{cell}|{arm}"] = hl
        log(f"f{FOLD} {cell}: outer nets ready, loss last " + " ".join(
            f"{a} {np.mean([h[-1] for h in rep['losses'][f'{cell}|{a}']]):.3f}" for a in ARMS[1:]))
        L_base = C["LB"][m].astype(np.float32)
        Ls = {a: {} for a in ARMS}
        for k in SHIFTS:
            Xs = xb.xs(3, "shift", k)
            counts = xb.counts(3, "shift", k)
            for arm in ARMS:
                K, H, ink = V[arm]
                ct = Cfg(Xs, xb.uw[3], 3, [0, 1, 2], [0, 1, 2], H)
                with torch.no_grad():
                    ZO = zrow(torch.stack([r122.resid(n, ct, ink) for n in nets[arm]]).mean(0)).cpu().numpy()
                if arm == "ctrl" and k == 0:
                    np.testing.assert_allclose(ZO, np.asarray(C["ZO"][m]), atol=2e-3)
                ZL = ct.lz().cpu().numpy()
                L_ship = fuse_np(C["LB"][m], ZO, ZL, e168.G1, e168.G2)
                Ls[arm][k] = final_L(e168.Day(counts, [0, 1, 2], 3, K), L_ship, L_base, LdaDay(ct, K))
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
    arms = [a for a in R[folds[0]]["arms"] if a not in ("ctrl", "crisp5")]
    res = {"folds": {}}
    for f in folds:
        c = R[f]["cells"]
        g = lambda a, ref: {m: float(np.mean([c[f"{m}|v{v}"][a]["ocf"] - c[f"{m}|v{v}"][ref]["ocf"] for v in range(3)]))
                            for m in MICE}
        gain_matched = {a: g(a, "crisp5") for a in arms}
        gain_ctrl = {a: g(a, "ctrl") for a in arms + ["crisp5"]}
        sel = max(arms, key=lambda a: (min(gain_matched[a].values()), np.mean(list(gain_matched[a].values()))))
        adv = np.mean(list(gain_matched[sel].values())) > 0 and min(gain_matched[sel].values()) >= 0
        outer = {a: {m: c[f"outer|{m}"][a]["ocf"] - c[f"outer|{m}"]["ctrl"]["ocf"] for m in MICE} for a in arms + ["crisp5"]}
        hit = {a: {m: c[f"outer|{m}"][a]["hit"] for m in MICE} for a in ["ctrl", "crisp5", *arms]}
        res["folds"][f] = dict(inner_vs_crisp5=gain_matched, inner_vs_ctrl=gain_ctrl, selected=sel, advance=bool(adv),
                               outer_vs_ctrl=outer, outer_hit=hit)
        log(f"f{f}: inner vs crisp5 {gain_matched} | vs ctrl {gain_ctrl} -> {sel} advance={adv}; outer {outer}")
    cand = np.concatenate([V[f][f"outer|{m}__{res['folds'][f]['selected']}"] for f in folds for m in MICE])
    ctrl = np.concatenate([V[f][f"outer|{m}__ctrl"] for f in folds for m in MICE])
    pz = paired_sample_bootstrap_z(cand, ctrl, seed=205)
    worst = min(res["folds"][f]["outer_vs_ctrl"][res["folds"][f]["selected"]][m] for f in folds for m in MICE)
    fold_pos = all(np.mean(list(res["folds"][f]["outer_vs_ctrl"][res["folds"][f]["selected"]].values())) > 0 for f in folds)
    res["rule1"] = dict(pooled=float((cand - ctrl).mean()), z=pz.get("z"), worst=worst,
                        inner_ok=all(res["folds"][f]["advance"] for f in folds), outer_ok=fold_pos)
    res["rule1"]["pass"] = bool(res["rule1"]["pooled"] > 0 and (pz.get("z") or 0) >= 1.5 and worst >= -0.5
                                and res["rule1"]["inner_ok"] and fold_pos)
    res["fixed_arm_pooled"] = {}
    for a in arms + ["crisp5"]:
        c2 = np.concatenate([V[f][f"outer|{m}__{a}"] for f in folds for m in MICE])
        res["fixed_arm_pooled"][a] = dict(delta=float((c2 - ctrl).mean()), **paired_sample_bootstrap_z(c2, ctrl, seed=2051))
    log(f"rule1 {res['rule1']} fixed " + str({a: round(v['delta'], 3) for a, v in res['fixed_arm_pooled'].items()}))
    (out / f"GATE_f{''.join(map(str, folds))}.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    run() if STAGE == "run" else gate()
