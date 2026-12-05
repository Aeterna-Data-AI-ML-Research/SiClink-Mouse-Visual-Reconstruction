#!/usr/bin/env python3
"""EXP122B_T2_LDA_FUSION (post-hoc extension of EXP122, disclosed as such) — zero new training.

Adds the closed-form 10·U Σ_day_drift KRR-LDA evidence (the base the EXP122 residual was trained on top of) as a
second, separately weighted term:   L = T2_1 + γ1·ẑ_metric·σ_row + γ2·ẑ_lda·σ_row .
(γ1, γ2, τ) are locked STRICTLY on the inner 3-day LODO folds (the held-out day is never read for tuning);
γ2 = 0 is in the grid and must reproduce the EXP122 arm exactly. All outer numbers are REAL exact PNG."""
from __future__ import annotations

import json
import os
import sys
import time

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, "/Volumes/pics/kaggle/SiClink/Untitled")
os.chdir("/Volumes/pics/kaggle/SiClink/Untitled")

import numpy as np
import torch

import scripts.run_exp122_t2_crossday as r122
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from siclink.exp121_core.common import (MASTER, MICE, ROOT, RUNS, build_x10, clean, corr_dc, exact_png, fold_ctx, kernel_t2,
                                        load_train, log, make_memo, retrieval_stats, util_t2, zg)
from siclink.exp121_core.metric import DEV, Metric
from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
FOLD = r122.FOLD
CACHE = ROOT / f".cache_tmp/exp122b_lda_fusion/f{FOLD}"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = RUNS / "exp122_t2_crossday"
G = 2408
G1 = r122.GAMMAS
G2 = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
TAUS, TAUS_SA, HP, SEEDS = r122.TAUS, r122.TAUS_SA, r122.HP, r122.SEEDS
tens, zrow, Cfg, posterior_t, fastu = r122.tens, r122.zrow, r122.Cfg, r122.posterior_t, r122.fastu


def fuse_np(L, z1, z2, g1, g2):
    """== add_evidence(L, z1, g1) when g2 == 0 (bit-exact code path)."""
    out = add_evidence(L, z1, g1)
    return (out + g2 * add_evidence(L, z2, None)).astype(np.float32) if g2 else out.astype(np.float32)


def main():
    t0 = time.time()
    import inspect

    print("CORE SCORING (closed-form, zero training):\n" + inspect.getsource(Cfg.lz) + inspect.getsource(fuse_np), flush=True)
    r2 = json.loads((OUT / f"REPORT_f{FOLD}.json").read_text())
    ctx = fold_ctx(FOLD)
    ids, pix, held, train_sessions = ctx["ids"], ctx["pix"], ctx["heldout_session"], ctx["train_sessions"]
    assert held not in train_sessions and len(train_sessions) == 3 and held == r2["heldout"]
    U2 = util_t2(FOLD)
    Ut = tens(U2)
    memo = make_memo(f"t2_f{FOLD}_run2b", [MASTER / f"memo_t2_f{FOLD}_run2.npz"])
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    rep = dict(experiment="EXP122B_T2_LDA_FUSION", fold=FOLD, heldout=held, device=str(DEV), post_hoc_extension=True, new_training=False, mice={})
    ZO, ZL, NEG, ZIN, ZLIN, LIN, LB = {}, {}, {}, {}, {}, {}, {}
    for mouse in MICE:
        m = rep["mice"][mouse] = dict(epoch_star=r2["mice"][mouse]["epoch_star"], epoch_boundary=r2["mice"][mouse]["epoch_boundary"])
        X, _ = build_x10(mouse, ctx, [0, 1, 2, 3], "r0123")
        X = [x.reshape(G, 4, -1) for x in X]
        sd = [x.std((0, 1)) for x in X]
        ref = np.mean(sd[:3], 0)
        X = [tens((x / np.maximum(s, 1e-6) * ref).astype(np.float32)) for x, s in zip(X, sd)]
        Uu = X[0].shape[-1] // 10
        uw = [unit_w_dead(split_half_reliability(load_train(mouse, s)[0][ids].astype(np.float32)), 0.25) for s in [*train_sessions, held]]
        zl = []
        for v in range(3):  # inner LODO: val day v, templates from the two other train days; held-out day never read
            a, b = [d for d in range(3) if d != v]
            assert v not in (a, b) and 3 not in (a, b, v)
            zl.append(Cfg(X, uw[v], v, [a, b], [a, b], H).lz())
        ZLIN[mouse] = torch.stack(zl)
        ZIN[mouse] = torch.load(r122.CACHE / f"inner_{mouse}.pt", map_location="cpu", weights_only=False)["Z"].to(DEV)
        LIN[mouse] = torch.stack([tens(np.load(MASTER / f"t2_inner_f{FOLD}_{mouse}_v{v}.npy")) for v in range(3)])
        ct = Cfg(X, uw[3], 3, [0, 1, 2], [0, 1, 2], H)
        S = []
        for seed in SEEDS:  # the EXP122 outer nets (trained on s1..s3 LODO only) — loaded, NOT retrained
            net = Metric(Uu, p_unit=HP["p_unit"], gain_sd=HP["gain_sd"], width=HP["width"], p_res=HP["p_res"]).to(DEV)
            net.load_state_dict(torch.load(r122.CACHE / f"outer_{mouse}_s{seed}.pt", map_location="cpu", weights_only=False)["state"])
            net.eval()
            S.append(r122.resid(net, ct, ink))
        ZO[mouse] = zrow(torch.stack(S).mean(0)).cpu().numpy()
        lz = ct.lz()
        ZL[mouse] = lz.cpu().numpy()
        perm = np.random.default_rng(0).permutation(G)
        qp = ct.Q[tens(perm)].mean(1) @ ct.AP.T - ct.bias
        a_ = ((qp - qp.mean(1, keepdim=True)) / qp.std(1, keepdim=True)).cpu().numpy()
        m["row_perm_err"] = float(np.abs(a_ - ZL[mouse][perm]).max())
        assert np.allclose(a_, ZL[mouse][perm], atol=1e-4), m["row_perm_err"]
        NEG[mouse] = ZL[mouse][:, np.random.default_rng(999).permutation(G)]  # templates assigned to shuffled glyph labels
        LB[mouse] = np.load(MASTER / f"t2_f{FOLD}_{mouse}.npz")["L_base"]
        m["lda_standalone"] = dict(**retrieval_stats(ZL[mouse]), corr_DC_vs_shipped=corr_dc(ZL[mouse], LB[mouse]),
                                   corr_DC_vs_metric=corr_dc(ZL[mouse], ZO[mouse]))
        log(f"{mouse} LDA standalone {m['lda_standalone']}")

    outer_fold, tune_folds = held, [train_sessions[v] for v in range(3)]
    assert outer_fold not in tune_folds

    def inner_fast(fn):
        return float(np.mean([fastu(Ut, (fn(m, v) @ Ut.T).argmax(-1)) for m in MICE for v in range(3)]))

    def fuse_t(L, z1, z2, g1, g2):
        return L + (g1 * z1 + g2 * z2) * L.std(1, keepdim=True)

    tau_sa = max(TAUS_SA, key=lambda t: inner_fast(lambda m, v: posterior_t(ZLIN[m][v], t)))
    grid = {(g1, g2, t): inner_fast(lambda m, v: posterior_t(fuse_t(LIN[m][v], ZIN[m][v], ZLIN[m][v], g1, g2), t))
            for g1 in G1 for g2 in G2 for t in TAUS}
    g1s, g2s, ts = max(grid, key=grid.get)
    t_ctrl = max(TAUS, key=lambda t: grid[(0.0, 0.0, t)])
    g2o, to = max(((g2, t) for g2 in G2 for t in TAUS), key=lambda k: grid[(0.0, k[0], k[1])])  # LDA-only arm (γ1 = 0)
    il2 = r2["inner_lock"]
    assert abs(grid[(il2["gamma_star"], 0.0, il2["tau_star"])] - il2["inner_fast_boosted"]) < 1e-3, "inner grid does not reproduce EXP122 at γ2=0"
    rep["inner_lock"] = dict(tau_sa=tau_sa, gamma_star=g1s, gamma2_star=g2s, tau_star=ts, tau_ctrl=t_ctrl, lda_only=dict(gamma2=g2o, tau=to),
                             inner_fast_anchor=grid[(0.0, 0.0, 0.17)], inner_fast_temp_ctrl=grid[(0.0, 0.0, t_ctrl)],
                             inner_fast_exp122=grid[(il2["gamma_star"], 0.0, il2["tau_star"])], inner_fast_lda_only=grid[(0.0, g2o, to)],
                             inner_fast_boosted=grid[(g1s, g2s, ts)],
                             boundary_saturation=dict(gamma=bool(g1s in (G1[0], G1[-1])), gamma2=bool(g2s in (G2[0], G2[-1])),
                                                      tau=bool(ts in (TAUS[0], TAUS[-1])), tau_sa=bool(tau_sa in (TAUS_SA[0], TAUS_SA[-1]))),
                             grid={f"g{a:g}_h{b:g}_t{c:g}": v for (a, b, c), v in grid.items()})
    log(f"INNER LOCK γ1*={g1s} γ2*={g2s} τ*={ts} | anchor={grid[(0.0, 0.0, 0.17)]:.3f} exp122={grid[(il2['gamma_star'], 0.0, il2['tau_star'])]:.3f} "
        f"lda_only={grid[(0.0, g2o, to)]:.3f} boosted_lda={grid[(g1s, g2s, ts)]:.3f}")

    arms = {
        "standalone": lambda m: (ZL[m], tau_sa),  # pure closed-form LDA, FIRST
        "negctrl_standalone": lambda m: (NEG[m], tau_sa),
        "T2_1_anchor_alpha0": lambda m: (LB[m], 0.17),
        "T2_1_temp_ctrl": lambda m: (LB[m], t_ctrl),
        "T2_1_boosted": lambda m: (fuse_np(LB[m], ZO[m], ZL[m], il2["gamma_star"], 0.0), il2["tau_star"]),  # EXP122 arm (parity)
        "T2_1_lda_only": lambda m: (fuse_np(LB[m], ZO[m], ZL[m], 0.0, g2o), to),
        "T2_1_boosted_lda": lambda m: (fuse_np(LB[m], ZO[m], ZL[m], g1s, g2s), ts),
    }
    sc = {}
    for name, fn in arms.items():
        per = {}
        for m in MICE:
            L, tau = fn(m)
            pred = (posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)
            if name in ("T2_1_boosted", "T2_1_anchor_alpha0"):
                assert np.array_equal(pred, np.load(r122.CACHE / f"pred_{name}_{m}.npy")), f"{name} does not reproduce EXP122 preds ({m})"
            per[m] = exact_png(ids[pred], ids, pix, memo)
            np.save(CACHE / f"pred_{name}_{m}.npy", pred)
        sc[name] = per
        log(f"EXACT {name:20s} m1={per['mice1'].mean():.4f} m2={per['mice2'].mean():.4f} mean={np.mean([per[x].mean() for x in MICE]):.4f}")
    cat = lambda d: np.concatenate([d[m] for m in MICE])
    summ = lambda k: dict(m1=float(sc[k]["mice1"].mean()), m2=float(sc[k]["mice2"].mean()), mean=float(np.mean([sc[k][m].mean() for m in MICE])))
    vs = lambda a, b: dict(**zg(cat(sc[a]), cat(sc[b])), d_m1=float(sc[a]["mice1"].mean() - sc[b]["mice1"].mean()),
                           d_m2=float(sc[a]["mice2"].mean() - sc[b]["mice2"].mean()))
    rep["exact"] = {k: summ(k) for k in arms}
    for k in ("T2_1_anchor_alpha0", "T2_1_boosted"):
        assert abs(rep["exact"][k]["mean"] - r2["exact"][k]["mean"]) < 1e-9
    rep["delta"] = dict(boosted_vs_T2_1=vs("T2_1_boosted_lda", "T2_1_anchor_alpha0"), boosted_vs_temp_ctrl=vs("T2_1_boosted_lda", "T2_1_temp_ctrl"),
                        boosted_lda_vs_exp122=vs("T2_1_boosted_lda", "T2_1_boosted"), lda_only_vs_T2_1=vs("T2_1_lda_only", "T2_1_anchor_alpha0"),
                        exp122_vs_T2_1=vs("T2_1_boosted", "T2_1_anchor_alpha0"), standalone_vs_T2_1=vs("standalone", "T2_1_anchor_alpha0"))
    d1, d2 = rep["delta"]["boosted_vs_T2_1"], rep["delta"]["boosted_vs_temp_ctrl"]
    g = rep["gates"] = dict(
        negctrl_exact_PNG=rep["exact"]["negctrl_standalone"]["mean"], negctrl_pass=bool(rep["exact"]["negctrl_standalone"]["mean"] <= 14.5),
        row_perm_err=max(rep["mice"][m]["row_perm_err"] for m in MICE),
        beat_shipped=bool(d1["delta"] >= 0.80 and d1["z"] >= 3.0), beat_temp_ctrl=bool(d2["delta"] >= 0.80 and d2["z"] >= 3.0),
        mouse_floor=bool(min(d1["d_m1"], d1["d_m2"]) >= -0.15))
    rep["verdict"] = "PASS_TO_STAGE3" if (g["beat_shipped"] and g["beat_temp_ctrl"] and g["mouse_floor"] and g["negctrl_pass"]) else "KILL"
    rep["wall_min"] = (time.time() - t0) / 60
    (OUT / f"REPORT_B_f{FOLD}.json").write_text(json.dumps(clean(rep), indent=1))
    il = dict(rep["inner_lock"])
    il.pop("grid")
    print(json.dumps(clean(dict(inner_lock=il, exact=rep["exact"], delta=rep["delta"], gates=g, verdict=rep["verdict"], wall_min=rep["wall_min"])), indent=1))
    assert g["negctrl_pass"], f"NEGATIVE CONTROL FAILED: {g['negctrl_exact_PNG']}"


if __name__ == "__main__":
    main()
