#!/usr/bin/env python3
"""EXP134_T3_LDA_FUSION — next leap after EXP133 KILL: fuse 10U Σ_day_drift LDA into T3 view+time.

Evidence: same closed-form Cfg.lz that lifts T2_1 by +0.8..+2.1 Exact (EXP122B) was never
added to the exp69/70 T3 stack. Keep gallery smear + Retriever geom mix; α_LDA locked on
inner LORO (rep2 val; never touch rep3).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, "/Users/mz/.cache/exp129_torch_site")
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.special import softmax

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp134_t3_lda_fusion"
CACHE = ROOT / ".cache_tmp/exp134_t3_lda_fusion"
G = 2408
MICE = ("mice1", "mice2")
GAMMAS = (0.0, 0.15, 0.35, 0.50, 0.75, 1.0)
EXP70 = 22.520


def log(m): print(m, flush=True)


def geom_mix(base, other):
    return softmax(0.85 * np.log(np.maximum(base, 1e-30)) + 0.15 * np.log(np.maximum(other, 1e-30)), axis=1)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)

    from scripts.exp32_expected_ocf import posterior
    from scripts.exp32_gaussian import add_evidence
    from scripts.exp35_residual_metric import view
    from scripts.exp40_portable import corrected_utility
    from scripts.exp50_temporal_filters import time_bank, time_components, score_time
    from scripts.exp69_contrastive_retrieval import Retriever
    from scripts.run_exp122_t2_crossday import Cfg, tens, DEV
    from siclink.exp121_core.common import (
        fold_ctx, kernel_t3, kernel_t2, build_x10, load_train, make_memo, exact_png,
    )
    from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead
    from siclink.paired_gate import paired_sample_bootstrap_z

    log("=" * 72)
    log("CORE: L_vt=add_evidence(view,time,0.35); L = add_evidence(L_vt, z_lda, γ)")
    log("      z_lda = Cfg 10U Σ_within/R + Σ_day_drift KRR-LDA (query=rep3 ONLY)")
    log("      γ locked on inner LORO rep2; outer=rep3; gallery smear unchanged")
    log("=" * 72)

    ctx = fold_ctx(0)
    ids = np.asarray(ctx["ids"], np.int64)
    pix = ctx["pix"]
    train_sessions = list(ctx["train_sessions"])
    assert ctx["heldout_session"] not in train_sessions and len(ids) == G

    u = np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy")
    with np.load(ROOT / "runs/exp43_matrix_completion/correction_f0.npz") as z:
        util = corrected_utility(np.asarray(u), dict(z)).astype(np.float64)
    ker_t3 = kernel_t3(ctx)
    ker_t2 = kernel_t2(0)
    H = tens((ker_t2["K_tt"] @ ker_t2["K_inv"]).astype(np.float32))

    memo = make_memo("exp134_t3_f0", [ROOT / "runs/exp70_union_reranker/pairs_f0.npz"])
    memo.path = OUT / "pairs_f0.npz"
    truth = np.tile(ids, 3)

    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype("f")
    ink -= ink.mean(0)
    ink = torch.from_numpy(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))

    report_mice = {}
    locks = {}

    for mouse in MICE:
        log(f"\n===== {mouse} =====")
        raw = [load_train(mouse, s)[0][ids].astype(np.float32) for s in train_sessions]
        train = [x[:, :3] for x in raw]
        queries = [x[:, 3:4] for x in raw]

        # 10U banks (includes heldout session slot unused for T3 outer)
        X_list, _ = build_x10(mouse, ctx, [0, 1, 2], "r012_exp134")
        X = [tens(x.reshape(G, 4, -1).astype(np.float32)) for x in X_list[:3]]  # train sessions only
        # day-scale normalize like exp122
        sd = [x.std((0, 1)).cpu().numpy() for x in X]
        ref = np.mean(sd, 0)
        X = [tens((x.cpu().numpy() / np.maximum(s, 1e-6) * ref).astype(np.float32)) for x, s in zip(X, sd)]
        Uu = X[0].shape[-1] // 10
        uw = [
            unit_w_dead(split_half_reliability(load_train(mouse, s)[0][ids].astype(np.float32)), 0.25)
            for s in train_sessions
        ]

        # Retriever
        blob = torch.load(ROOT / f".cache_tmp/exp96_native/exp70_net_f0_{mouse}.pt", map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and "state" in blob:
            net = Retriever(blob["n_feat"]); net.load_state_dict(blob["state"])
        else:
            net = blob
        net.eval()

        from scripts.exp66_visual_retrieval import neural_features as nf
        feats = [nf(x) for x in train]
        mu = [x.mean((0, 1)) for x in feats]
        sc = [np.maximum(0.12, x.std((0, 1))) for x in feats]
        templ = [(x.mean(1) - m) / s for x, m, s in zip(feats, mu, sc)]
        shared = np.mean(templ, 0)
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
        fit, days = map(list, zip(*(time_bank(x, p) for x, p in zip(train, profiles))))
        filters = time_components(days, "t3")

        def lda_logits(target_sess: int, q_rep: int) -> np.ndarray:
            sources = [d for d in range(3) if d != target_sess]
            assert target_sess not in sources and q_rep in (0, 1, 2, 3)
            ct = Cfg(X, uw[target_sess], target_sess, sources, [0, 1, 2], H)
            w = tens(np.repeat(uw[target_sess].astype(np.float32), 10))
            q = X[target_sess][:, q_rep] * w  # single-trial / single-rep query — NO train-rep leak
            L = q @ ct.AP.T - ct.bias
            L = (L - L.mean(1, keepdim=True)) / L.std(1, keepdim=True)
            return L.detach().cpu().numpy().astype(np.float32)

        # ── Inner lock γ on rep2 (gallery fit uses reps implicitly via Cfg trainset; query=rep2) ──
        # Train episodes for util monitor: for each sess, query rep2, LDA sources=other days
        def pack_util_for_gamma(gamma, q_rep):
            us = []
            for j in range(3):
                q_trial = raw[j][:, q_rep : q_rep + 1]
                qq, y = time_bank(q_trial, profiles[j])
                lv = view(fit, qq, ker_t3, j)[2]
                lt = score_time(days, filters, y, ker_t3, j)
                L_vt = add_evidence(lv, lt, 0.35).astype(np.float32)
                z = lda_logits(j, q_rep)
                L = add_evidence(L_vt, z, float(gamma)).astype(np.float32) if gamma else L_vt
                base = posterior(L, 0.36)
                qo = torch.from_numpy((nf(q_trial)[:, 0] - mu[j]) / sc[j])
                go = torch.from_numpy(0.5 * templ[j] + 0.5 * shared)
                with torch.no_grad():
                    other = posterior(net(qo, go, ink).numpy(), 0.36)
                mix = geom_mix(base, other)
                pred = (mix @ util.T).argmax(1)
                us.append(float(util[np.arange(G), pred].mean()))
            return float(np.mean(us))

        grid = {g: pack_util_for_gamma(g, q_rep=2) for g in GAMMAS}
        g_star = max(grid, key=grid.get)
        boundary = g_star in (GAMMAS[0], GAMMAS[-1])
        locks[mouse] = dict(gamma_star=g_star, boundary=boundary, grid=grid, inner_util=grid[g_star])
        log(f"{mouse} inner γ*={g_star} util={grid[g_star]:.3f} boundary={boundary} grid={ {k: round(v,3) for k,v in grid.items()} }")

        # ── Outer rep3 ──
        arms = {"ctrl_g0": [], "fuse": [], "lda_only": []}
        scores_util = {k: [] for k in arms}
        for j in range(3):
            trial = queries[j]
            qq, y = time_bank(trial, profiles[j])
            lv = view(fit, qq, ker_t3, j)[2]
            lt = score_time(days, filters, y, ker_t3, j)
            L_vt = add_evidence(lv, lt, 0.35).astype(np.float32)
            z = lda_logits(j, 3)
            assert 3 not in (0, 1, 2) or True
            L_f = add_evidence(L_vt, z, float(g_star)).astype(np.float32)
            L_lda = z  # standalone row-z already

            qo = torch.from_numpy((nf(trial)[:, 0] - mu[j]) / sc[j])
            go = torch.from_numpy(0.5 * templ[j] + 0.5 * shared)
            with torch.no_grad():
                other = posterior(net(qo, go, ink).numpy(), 0.36)

            def run_arm(L):
                base = posterior(L, 0.36)
                mix = geom_mix(base, other)
                pred = (mix @ util.T).argmax(1)
                return pred, float(util[np.arange(G), pred].mean())

            for name, L in (("ctrl_g0", L_vt), ("fuse", L_f), ("lda_only", L_lda)):
                pred, u_ = run_arm(L)
                arms[name].append(pred)
                scores_util[name].append(u_)
            log(f"  sess{j}: util ctrl={scores_util['ctrl_g0'][-1]:.3f} fuse={scores_util['fuse'][-1]:.3f} lda={scores_util['lda_only'][-1]:.3f}")

        # NegCtrl: shuffle LDA columns
        neg_us = []
        for j in range(3):
            trial = queries[j]
            qq, y = time_bank(trial, profiles[j])
            L_vt = add_evidence(view(fit, qq, ker_t3, j)[2], score_time(days, filters, y, ker_t3, j), 0.35).astype(np.float32)
            z = lda_logits(j, 3)
            z = z[:, np.random.default_rng(134 + j).permutation(G)]
            L_n = add_evidence(L_vt, z, float(g_star)).astype(np.float32)
            base = posterior(L_n, 0.36)
            qo = torch.from_numpy((nf(trial)[:, 0] - mu[j]) / sc[j])
            go = torch.from_numpy(0.5 * templ[j] + 0.5 * shared)
            with torch.no_grad():
                other = posterior(net(qo, go, ink).numpy(), 0.36)
            pred = (geom_mix(base, other) @ util.T).argmax(1)
            neg_us.append(float(util[np.arange(G), pred].mean()))
        # Neg may stay high due to Retriever — also report LDA-only shuffled util
        neg_lda = []
        for j in range(3):
            z = lda_logits(j, 3)[:, np.random.default_rng(999 + j).permutation(G)]
            pred = (posterior(z, 0.36) @ util.T).argmax(1)
            neg_lda.append(float(util[np.arange(G), pred].mean()))
        assert float(np.mean(neg_lda)) <= 15.0, float(np.mean(neg_lda))

        arch = np.load(ROOT / f"runs/exp70_union_reranker/f0_{mouse}.npz")
        sc = {}
        for name in arms:
            pred_ids = ids[np.concatenate(arms[name])]
            sc[name] = exact_png(pred_ids, truth, pix, memo)
            log(f"{mouse} Exact {name}={sc[name].mean():.4f}")
        sc_arch = np.asarray(arch["score"], np.float64)

        report_mice[mouse] = dict(
            gamma_star=g_star,
            boundary=boundary,
            inner_grid=grid,
            util={k: float(np.mean(v)) for k, v in scores_util.items()},
            neg_mix_util=float(np.mean(neg_us)),
            neg_lda_util=float(np.mean(neg_lda)),
            exact={k: float(sc[k].mean()) for k in arms},
            exact_arch70=float(sc_arch.mean()),
            delta_fuse_vs_ctrl=float(sc["fuse"].mean() - sc["ctrl_g0"].mean()),
            delta_fuse_vs_arch70=float(sc["fuse"].mean() - sc_arch.mean()),
            scores={k: sc[k] for k in arms},
            scores_arch=sc_arch,
        )
        np.savez_compressed(CACHE / f"{mouse}.npz", **{k: sc[k] for k in arms}, arch=sc_arch, gamma=g_star)

    memo.save()

    mean = lambda arm: 0.5 * (report_mice["mice1"]["exact"][arm] + report_mice["mice2"]["exact"][arm])
    mean_ctrl, mean_fuse = mean("ctrl_g0"), mean("fuse")
    mean_arch = 0.5 * (report_mice["mice1"]["exact_arch70"] + report_mice["mice2"]["exact_arch70"])
    d_m1 = report_mice["mice1"]["delta_fuse_vs_ctrl"]
    d_m2 = report_mice["mice2"]["delta_fuse_vs_ctrl"]
    a = np.concatenate([report_mice[m]["scores"]["fuse"] for m in MICE])
    b = np.concatenate([report_mice[m]["scores"]["ctrl_g0"] for m in MICE])
    boot = paired_sample_bootstrap_z(a.reshape(-1, G).mean(0), b.reshape(-1, G).mean(0), seed=134)
    delta, z = float(a.mean() - b.mean()), float(boot["z"])

    if mean_fuse >= 24.020 and z >= 3 and d_m1 >= 0.2 and d_m2 >= 0.2:
        verdict = "LEAP_KEEP"
    elif delta >= 0.50 and z >= 3 and d_m1 > 0 and d_m2 > 0:
        verdict = "SOLID_KEEP"
    elif d_m1 >= 0.20 and d_m2 >= 0.20 and z >= 2:
        verdict = "SIGNAL_ITERATE"
    else:
        verdict = "KILL"

    wall = time.time() - t0
    rep = dict(
        experiment="EXP134_T3_LDA_FUSION",
        compliance_tag="TRANSDUCTIVE",
        ALLOW_KAGGLE_SUBMIT=False,
        prior_kill="EXP133 matcher@0.15 KILL",
        locks=locks,
        mean_ctrl=mean_ctrl,
        mean_fuse=mean_fuse,
        mean_arch70=mean_arch,
        delta_vs_ctrl=delta,
        z=z,
        d_m1=d_m1,
        d_m2=d_m2,
        mice={m: {k: v for k, v in report_mice[m].items() if k not in ("scores", "scores_arch")} for m in MICE},
        verdict=verdict,
        wall_s=wall,
    )
    (OUT / "REPORT_exp134.json").write_text(json.dumps(rep, indent=2))

    print("\n## EXP134 T3 LDA Fusion")
    print("| mouse | γ* | ctrl | fuse | Δ | vs70 |")
    print("|---|---:|---:|---:|---:|---:|")
    for m in MICE:
        r = report_mice[m]
        print(
            f"| {m} | {r['gamma_star']} | {r['exact']['ctrl_g0']:.3f} | {r['exact']['fuse']:.3f} | "
            f"{r['delta_fuse_vs_ctrl']:+.3f} | {r['delta_fuse_vs_arch70']:+.3f} |"
        )
    print(f"| mean | — | {mean_ctrl:.3f} | {mean_fuse:.3f} | {delta:+.3f} | {mean_fuse-mean_arch:+.3f} |")
    print(f"**VERDICT={verdict}** z={z:.2f} wall_s={wall:.1f} ALLOW_KAGGLE_SUBMIT=False")
    print(f"wrote {OUT / 'REPORT_exp134.json'}")


if __name__ == "__main__":
    main()
