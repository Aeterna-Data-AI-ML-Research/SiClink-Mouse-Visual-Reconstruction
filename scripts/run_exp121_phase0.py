#!/usr/bin/env python3
"""EXP121 Phase 0 — parity + closed-form tests 1-3 (CPU, zero training). Usage: --part t3 | t2 --fold {0,1}"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "3")
sys.path.insert(0, "/Volumes/pics/kaggle/SiClink/Untitled")
os.chdir("/Volumes/pics/kaggle/SiClink/Untitled")

import numpy as np
import torch
from scipy.linalg import cholesky, solve, solve_triangular

from siclink.exp121_core.common import (MASTER, MICE, ROOT, RUNS, clean, exact_png, fold_ctx, kernel_t2, kernel_t3,
                                        load_task1, load_train, log, make_memo, util_t2, util_t3, zg)
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence, signed_templates
from scripts.exp50_temporal_filters import project, time_bank, time_components, score_time
from siclink.exp95a_core.locked import CovHooks, HookedGaussianEncoder, _prior, _within_cov, corrected_counts, hooked_view
from siclink.exp95_s1.hooks import S1Hooks, score_time_gamma, split_half_reliability, unit_w_dead
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
torch.set_num_threads(3)
GATE = 0.40
OUT = RUNS / "exp121_master"


def fast(U, pred, truth):
    return U[pred, truth].astype(np.float64)


def kurt_stats(resid, cov):
    """Excess kurtosis of whitened single-trial residuals + χ² over-dispersion of ||r||²."""
    Lc = cholesky(cov, lower=True)
    rw = solve_triangular(Lc, resid.T, lower=True).T
    m2 = (rw**2).mean()
    k = float((rw**4).mean() / m2**2 - 3)
    n2 = (rw**2).sum(1) / m2
    D = rw.shape[1]
    return dict(excess_kurtosis=k, norm2_var_over_2D=float(n2.var() / (2 * D)), D=D, n=len(rw))


def maha(f, t, cov):
    Lc = cholesky(cov, lower=True)
    fw = solve_triangular(Lc, f.T.astype(np.float64), lower=True).T
    tw = solve_triangular(Lc, t.T.astype(np.float64), lower=True).T
    return (fw**2).sum(1)[:, None] - 2 * fw @ tw.T + (tw**2).sum(1)[None]


def student_arms(d2, D):
    arms = {"gauss": -0.5 * d2}
    for nu in (3.0, 8.0, 20.0):
        arms[f"t_nu{nu:g}"] = -0.5 * (nu + D) * np.log1p(d2 / nu)
    return arms


def st_x(days, filt, query, kernel, session, *, shrink, gamma, extra=None, w=0.0, beta_drift=0.0, transfer=False,
         tw_proj=None, beta_tw=0.0):
    """Exact copy of score_time / score_time_gamma with optional cov pooling, Σ_day_drift, split-repeat transfer."""
    xs = [project(x, filt) for x in days]
    obs = project(query, filt)
    if transfer:  # exp73 transfer on signed GEVP features (no ≥0 clamp)
        src = _prior(xs)
        parts = []
        for a, b, c, d in [(0, 1, 2, 3), (2, 3, 0, 1)]:
            x, y = obs[:, a], obs[:, b]
            mu = (x.mean(0) + y.mean(0)) * 0.5
            x, y = x - mu, y - mu
            cov = (x.T @ x + y.T @ y) / (2 * len(x))
            cross = (x.T @ y + y.T @ x) / (2 * len(x))
            reg = 0.25 * cov.diagonal().mean() * np.eye(len(cov))
            mapper = solve(cov + reg, cross + reg @ src, assume_a="pos")
            parts.append((obs[:, [c, d]] - mu) @ mapper + mu)
        tr = np.concatenate(parts, 1)[:, np.argsort(np.roll([0, 1, 2, 3], -2))]
        obs = 0.75 * obs + 0.25 * tr
    means, cov = [], []
    for x in xs:
        m = x.mean(1)
        means.append(m - m.mean(0))
        e = (x - m[:, None]).reshape(-1, m.shape[1])
        cov.append(e.T @ e / (len(m) * (x.shape[1] - 1)))
    wts = np.ones(len(xs)) / len(xs)
    if session is not None:
        wts *= 0.5
        wts[session] += 0.5
    m = np.tensordot(wts, np.array(means), 1)
    c = np.tensordot(wts, np.array(cov), 1)
    if extra is not None and w > 0:
        c = (1 - w) * c + w * extra
    if beta_drift > 0:
        M = np.stack(means, 0)
        d = (M - M.mean(0)[None]).reshape(-1, M.shape[-1])
        c = c + beta_drift * (d.T @ d / max(len(d) - 1, 1))
    if tw_proj is not None and beta_tw > 0:
        c = (1 - beta_tw) * c + beta_tw * tw_proj
    mean = gamma * signed_templates(m, kernel)[0] + (1 - gamma) * m
    x = obs.mean(1)
    x = x - (x.mean(0) if session is None else xs[session].mean((0, 1)))
    c = (1 - shrink) * c + shrink * np.diag(c.diagonal()) + max(0.025, 0.2 * np.median(c.diagonal())) * np.eye(len(c))
    return x @ solve(c, mean.T, assume_a="pos")


# ═════════════════════════ T3 (fold 0) ═════════════════════════
def part_t3():
    import joblib
    from scripts.exp69_contrastive_retrieval import Retriever, neural_features as nf69
    from scripts.exp35_residual_metric import view
    from scripts.exp70_union_reranker import rescore

    ctx = fold_ctx(0)
    ids, pix = ctx["ids"], ctx["pix"]
    n = len(ids)
    assert ctx["train_sessions"] == ["session1", "session2", "session3"] and ctx["heldout_session"] == "session4"
    kernel = kernel_t3(ctx)
    U3 = util_t3(0)
    memo = make_memo("t3_f0", [ROOT / ".cache_tmp/exp96_native/t3_pairs_f0.npz", RUNS / "exp70_union_reranker/pairs_f0.npz"])
    ink = pix[ids].reshape(n, 16, 4, 16, 4).mean((2, 4)).reshape(n, -1).astype("f")
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8)
    ink = torch.from_numpy(ink * 16)
    truth = np.tile(np.arange(n), 3)
    WS = (0.30, 0.573, 0.80)
    rep = dict(parity={}, test1={}, test2={})
    preds = {}  # arm -> {mouse: pred idx}
    for mouse in MICE:
        raw = [load_train(mouse, s)[0][ids].astype(np.float32) for s in ctx["train_sessions"]]
        train = [x[:, :3] for x in raw]
        queries = [x[:, 3:4] for x in raw]
        blob = torch.load(ROOT / f".cache_tmp/exp96_native/exp70_net_f0_{mouse}.pt", map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and "state" in blob:
            net = Retriever(blob["n_feat"])
            net.load_state_dict(blob["state"])
        else:
            net = blob
        net.eval()
        model = joblib.load(ROOT / f".cache_tmp/exp96_native/exp70_ranker_f0_{mouse}.joblib")
        feats = [nf69(x) for x in train]
        mu = [x.mean((0, 1)) for x in feats]
        sc = [np.maximum(0.12, x.std((0, 1))) for x in feats]
        templ = [(x.mean(1) - m) / s for x, m, s in zip(feats, mu, sc)]
        shared = np.mean(templ, 0)
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
        fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
        fit, days = list(fit), list(days)
        filters = time_components(days, "t3")
        enc = HookedGaussianEncoder(fit, kernel, CovHooks())
        store = {k: [] for k in ("base", "other", "revised", "q", "g")}
        arms = {}
        kur, hv_diff, tr_ratio = [], [], []

        def put(name, P):
            arms.setdefault(name, []).append(np.argmax(P @ U3.T, 1))

        for j, trial in enumerate(queries):
            q, y = time_bank(trial, profiles[j])
            lv = view(fit, q, kernel, j)[2]
            lt = score_time(days, filters, y, kernel, j)
            base = posterior(add_evidence(lv, lt, 0.35), 0.36)
            qo = torch.from_numpy((nf69(trial)[:, 0] - mu[j]) / sc[j])
            go = torch.from_numpy(0.5 * templ[j] + 0.5 * shared)
            with torch.no_grad():
                other = posterior(net(qo, go, ink).numpy(), 0.36)
            revised, _ = rescore(model, base, other, qo.numpy(), go.numpy())
            for k, v in zip(store, (base, other, revised, qo.numpy(), go.numpy())):
                store[k].append(np.asarray(v, np.float32))
            put("shipped_stack", revised)
            put("shipped_base_standalone", base)
            # ── Test 1: same-session test/task1 noise Σ (340×19 = 6,460 df) pooled into view + score_time ──
            hv = hooked_view(fit, q, kernel, j, CovHooks())[2]
            hv_diff.append(float(np.abs(hv - lv).max()))
            lt0 = st_x(days, filters, y, kernel, j, shrink=0.45, gamma=0.75)
            assert np.allclose(lt0, lt, atol=1e-6), "st_x stock parity"
            X1 = load_task1(mouse, ctx["train_sessions"][j])[0].astype(np.float32)
            q1, y1 = time_bank(X1, profiles[j])
            scale = enc.scales[j]
            C1 = _within_cov(2 * np.sqrt(q1 + 0.375)) / np.outer(scale, scale)
            C1p = _within_cov(project(y1, filters))
            tr_ratio.append(float(np.trace(C1) / np.trace(0.5 * (enc.covs[j] + np.mean(enc.covs, 0)))))
            for w in WS:
                lvw = hooked_view(fit, q, kernel, j, CovHooks(extra_within_cov=C1, extra_within_weight=w))[2]
                ltw = st_x(days, filters, y, kernel, j, shrink=0.45, gamma=0.75, extra=C1p, w=w)
                bw = posterior(add_evidence(lvw, ltw, 0.35), 0.36)
                put(f"t1cov_w{w:g}_standalone", bw)
                put(f"t1cov_w{w:g}_stack", rescore(model, bw, other, qo.numpy(), go.numpy())[0])
            # ── Test 2: Student-t vs Gaussian Mahalanobis (standalone, 6U Anscombe view space) ──
            f_, t_, _ = view(fit, q, kernel, j)
            cov = enc._regularize(0.5 * (enc.covs[j] + np.mean(enc.covs, 0)))
            st = enc.standard[j]
            resid = ((st - st.mean(1, keepdims=True)) * np.sqrt(3 / 2)).reshape(-1, st.shape[-1])
            kur.append(kurt_stats(resid[::3], cov))
            for name, L in student_arms(maha(f_, t_, cov), f_.shape[1]).items():
                for tau in (0.2, 0.36, 0.6):
                    put(f"mah_{name}_tau{tau:g}", posterior(L.astype(np.float32), tau))
            log(f"T3 {mouse} session {j} done")
        np.savez(MASTER / f"t3_f0_{mouse}.npz", **{k: np.stack(v) for k, v in store.items()})
        for name, v in arms.items():
            preds.setdefault(name, {})[mouse] = np.concatenate(v)
        arch = np.load(RUNS / f"exp70_union_reranker/f0_{mouse}.npz")
        mism = int((ids[preds["shipped_stack"][mouse]] != arch["pred"]).sum())
        ex = exact_png(ids[preds["shipped_stack"][mouse]], ids[truth], pix, memo)
        rep["parity"][mouse] = dict(regen_exact=float(ex.mean()), archived=float(arch["score"].mean()), pred_mismatch=mism,
                                    hooked_view_vs_stock_maxabs=float(np.max(hv_diff)), task1_trace_ratio=tr_ratio)
        rep["test2"][f"kurtosis_{mouse}"] = kur
        log(f"T3 parity {mouse}: regen={ex.mean():.4f} archived={arch['score'].mean():.4f} mismatched_preds={mism}")
        # Archived exp70 predictions are the parity anchor. The exp96-cached Retriever/ranker were RETRAINED in exp96
        # (not byte-identical weights) → regenerated posteriors are reported separately as REGEN anchor (never silently swapped).
        assert abs(ex.mean() - arch["score"].mean()) < 0.5, "exp70 regen sanity FAILED"
    f0 = np.mean([rep["parity"][m]["archived"] for m in MICE])
    assert abs(f0 - 22.520) < 0.01, f0
    rep["parity"]["fold0_archived_mean"] = float(f0)
    rep["parity"]["fold0_regen_mean"] = float(np.mean([rep["parity"][m]["regen_exact"] for m in MICE]))
    rep["parity"]["note"] = "archived exp70 f0 = 22.520 asserted from runs/exp70_union_reranker/f0_*.npz; regen uses exp96-retrained net+ranker (REGEN anchor)"

    def fmean(name):
        return {m: float(fast(U3, preds[name][m], truth).mean()) for m in MICE}

    def row(name, ref):
        a, b = fmean(name), fmean(ref)
        d = float(np.mean([a[m] - b[m] for m in MICE]))
        r = dict(fast_m1=a["mice1"], fast_m2=a["mice2"], fast_delta=d, ref=ref, exact=None)
        if d >= GATE:
            sa = np.concatenate([exact_png(ids[preds[name][m]], ids[truth], pix, memo) for m in MICE])
            sb = np.concatenate([exact_png(ids[preds[ref][m]], ids[truth], pix, memo) for m in MICE])
            r["exact"] = dict(cand=float(sa.mean()), ref=float(sb.mean()), **zg(sa, sb),
                              m1=float(sa[:len(truth)].mean() - sb[:len(truth)].mean()),
                              m2=float(sa[len(truth):].mean() - sb[len(truth):].mean()))
        return r

    for w in WS:
        rep["test1"][f"w{w:g}_standalone"] = row(f"t1cov_w{w:g}_standalone", "shipped_base_standalone")
        rep["test1"][f"w{w:g}_stack"] = row(f"t1cov_w{w:g}_stack", "shipped_stack")
    best = {}
    for name in ("gauss", "t_nu3", "t_nu8", "t_nu20"):
        best[name] = max(((np.mean(list(fmean(f"mah_{name}_tau{t:g}").values())), t) for t in (0.2, 0.36, 0.6)))
    for name in ("t_nu3", "t_nu8", "t_nu20"):
        r = row(f"mah_{name}_tau{best[name][1]:g}", f"mah_gauss_tau{best['gauss'][1]:g}")
        r["tau_best_outer_optimistic"] = dict(cand=best[name][1], gauss=best["gauss"][1])
        rep["test2"][name] = r
    rep["fast_shipped"] = dict(stack=fmean("shipped_stack"), base=fmean("shipped_base_standalone"))
    (OUT / "phase0_t3.json").write_text(json.dumps(clean(rep), indent=1))
    log("T3 part done → phase0_t3.json")
    print(json.dumps(clean(rep), indent=1)[:6000])


# ═════════════════════════ T2 (fold 0 = s4 easy, fold 1 = s3 hard) ═════════════════════════
def neural_features4(raw, unit_w):
    windows = [(3, 7), (7, 11), (11, 16), (16, 23)]
    counts = np.stack([raw[..., a:b].sum(-1) for a, b in windows], -1) * unit_w[None, None, :, None]
    return np.sqrt(counts + 0.375).reshape(*raw.shape[:2], -1).astype(np.float32)


def part_t2(fold):
    from scripts.exp76_match import embed

    ctx = fold_ctx(fold)
    ids, pix = ctx["ids"], ctx["pix"]
    n = len(ids)
    kernel = kernel_t2(fold)
    U2 = util_t2(fold)
    memo = make_memo(f"t2_f{fold}", [ROOT / f".cache_tmp/exp96_native/png_t2_f{fold}.npz"])
    beta_star = json.loads((RUNS / "exp95_s1_core/REPORT_exp95_s1.json").read_text())["beta_star"]
    pre = json.loads((RUNS / "exp96_session_native/REPORT_exp96.json").read_text())["preflight"]["T2_1"]["per_day"]
    key = {0: "s4_f0", 1: "s3_f1", 2: "s2_f2", 3: "s1_f3"}[fold]
    truth = np.arange(n)
    rep = dict(fold=fold, heldout=ctx["heldout_session"], parity={}, test1={}, test2={}, test3={})
    preds = {}
    for mouse in MICE:
        assert ctx["heldout_session"] not in ctx["train_sessions"]
        raws = [load_train(mouse, s)[0][ids].astype(np.float32) for s in [*ctx["train_sessions"], ctx["heldout_session"]]]
        train = [x[:, :3] for x in raws[:3]]
        trial = raws[3]
        uw = unit_w_dead(split_half_reliability(trial), 0.25)  # TRANSDUCTIVE unlabeled target-day dead_p0.25
        wr = lambda x: x * uw[None, None, :, None]
        train_w, trial_w = [wr(x) for x in train], wr(trial)
        profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train_w]
        fit, days = map(list, zip(*(time_bank(x, p) for x, p in zip(train_w, profiles))))
        q, y = time_bank(trial_w, np.mean(profiles, 0))
        beta = float(beta_star[mouse])
        hk = lambda **kw: S1Hooks(beta_target_within=beta, gamma_krr=0.96, **kw)
        locked_q = corrected_counts(fit, q, "locked")
        z_q = 2 * np.sqrt(locked_q + 0.375)
        tw = _within_cov(z_q) if beta > 0 else None
        l_view = hooked_view(fit, locked_q, kernel, None, hk(), target_within=tw)[2]
        filters = time_components(days, "t2")
        tw_p = _within_cov(project(y, filters)) if beta > 0 else None
        l_time = score_time_gamma(days, filters, y, kernel, None, hk(), target_within_proj=tw_p)
        stx = lambda **kw: st_x(days, filters, y, kernel, None, shrink=0.40, gamma=0.96, tw_proj=tw_p, beta_tw=beta, **kw)
        assert np.allclose(stx(), l_time, atol=1e-6), "st_x gamma parity"
        net = torch.load(ROOT / f".cache_tmp/exp91_t2_4fold/matcher_{mouse}_f{fold}.pt", map_location="cpu",
                         weights_only=False)["net"]
        net.eval()
        src = [neural_features4(x, uw) for x in train]
        gal = np.mean([embed(net, x, x.mean((0, 1)), np.maximum(x.std((0, 1)), 0.12)) for x in src], 0)
        gal /= np.maximum(np.linalg.norm(gal, axis=1, keepdims=True), 1e-7)
        xq = neural_features4(trial, uw)
        match = embed(net, xq, xq.mean((0, 1)), np.maximum(xq.std((0, 1)), 0.12)) @ gal.T

        def full(lv, ltm):
            return add_evidence(add_evidence(lv, ltm, 0.75).astype(np.float32), match, 0.15).astype(np.float32)

        def put(name, L, tau=0.17):
            preds.setdefault(name, {})[mouse] = np.argmax(posterior(L.astype(np.float32), tau) @ U2.T, 1)

        L_base = full(l_view, l_time)
        np.savez(MASTER / f"t2_f{fold}_{mouse}.npz", L_base=L_base, l_view=l_view, l_time=l_time, match=match, uw=uw)
        put("T2_1", L_base)
        ex = exact_png(ids[preds["T2_1"][mouse]], ids[truth], pix, memo)
        rep["parity"][mouse] = dict(regen_exact=float(ex.mean()), archived=float(pre[key][mouse]["t21"]))
        log(f"T2 f{fold} parity {mouse}: regen={ex.mean():.4f} archived={pre[key][mouse]['t21']:.4f}")
        assert abs(ex.mean() - pre[key][mouse]["t21"]) < 0.02, "T2_1 parity FAILED"
        # ── Test 3: Σ_day_drift + exp73 transfer on score_time 3U GEVP (+ dead_p0.25 already in) ──
        for bd, tr in ((0.25, False), (1.0, False), (0.0, True), (0.25, True), (1.0, True)):
            put(f"t3_drift{bd:g}_transfer{int(tr)}", full(l_view, stx(beta_drift=bd, transfer=tr)))
        # ── Test 1: source-day test/task1 noise (3 × 6,460 df) pooled into view + score_time cov ──
        C1s, C1ps = [], []
        for si, s in enumerate(ctx["train_sessions"]):
            q1, y1 = time_bank(wr(load_task1(mouse, s)[0].astype(np.float32)), profiles[si])
            std = np.maximum((2 * np.sqrt(fit[si] + 0.375)).mean(1).std(0), 0.08)
            C1s.append(_within_cov(2 * np.sqrt(q1 + 0.375)) / np.outer(std, std))
            C1ps.append(_within_cov(project(y1, filters)))
        C1, C1p = np.mean(C1s, 0), np.mean(C1ps, 0)
        lv0 = hooked_view(fit, locked_q, kernel, None, hk(extra_within_cov=C1, extra_within_weight=1e-9), target_within=tw)[2]
        put("t1cov_ctrl_hooked_w0", full(lv0, l_time))
        rep["parity"][mouse]["hooked_evidence_w0_vs_T21_maxabs"] = float(np.abs(lv0 - l_view).max())
        for w in (0.30, 0.573):
            lvw = hooked_view(fit, locked_q, kernel, None, hk(extra_within_cov=C1, extra_within_weight=w), target_within=tw)[2]
            put(f"t1cov_w{w:g}", full(lvw, stx(extra=C1p, w=w)))
        # ── Test 2: Student-t vs Gaussian (standalone 6U view space, R=4 query mean) ──
        f_, t_, _ = hooked_view(fit, locked_q, kernel, None, CovHooks(), baseline=False)
        enc = HookedGaussianEncoder(fit, kernel, CovHooks())
        cov = enc._regularize(np.mean(enc.covs, 0))
        st = enc.standard[0]
        resid = ((st - st.mean(1, keepdims=True)) * np.sqrt(3 / 2)).reshape(-1, st.shape[-1])
        rep["test2"][f"kurtosis_{mouse}"] = kurt_stats(resid[::3], cov)
        d2 = maha(f_, t_, cov)
        d2 *= f_.shape[1] / np.median(d2.min(1))  # unlabeled scale calibration (drift + R=4 mismatch)
        for name, L in student_arms(d2, f_.shape[1]).items():
            for tau in (0.1, 0.17, 0.3, 0.6):
                put(f"mah_{name}_tau{tau:g}", L, tau)
        log(f"T2 f{fold} {mouse} variants done")

    def fmean(name):
        return {m: float(fast(U2, preds[name][m], truth).mean()) for m in MICE}

    def row(name, ref):
        a, b = fmean(name), fmean(ref)
        d = float(np.mean([a[m] - b[m] for m in MICE]))
        r = dict(fast_m1=a["mice1"], fast_m2=a["mice2"], fast_delta=d, fast_d_m1=a["mice1"] - b["mice1"],
                 fast_d_m2=a["mice2"] - b["mice2"], ref=ref, exact=None)
        if d >= GATE:
            sa = np.concatenate([exact_png(ids[preds[name][m]], ids[truth], pix, memo) for m in MICE])
            sb = np.concatenate([exact_png(ids[preds[ref][m]], ids[truth], pix, memo) for m in MICE])
            r["exact"] = dict(cand=float(sa.mean()), ref=float(sb.mean()), **zg(sa, sb),
                              m1=float(sa[:n].mean() - sb[:n].mean()), m2=float(sa[n:].mean() - sb[n:].mean()))
        return r

    for bd, tr in ((0.25, False), (1.0, False), (0.0, True), (0.25, True), (1.0, True)):
        rep["test3"][f"drift{bd:g}_transfer{int(tr)}"] = row(f"t3_drift{bd:g}_transfer{int(tr)}", "T2_1")
    for w in (0.30, 0.573):
        rep["test1"][f"w{w:g}_vs_T2_1"] = row(f"t1cov_w{w:g}", "T2_1")
        rep["test1"][f"w{w:g}_vs_hooked_w0"] = row(f"t1cov_w{w:g}", "t1cov_ctrl_hooked_w0")
    rep["test1"]["hooked_w0_vs_T2_1"] = row("t1cov_ctrl_hooked_w0", "T2_1")
    taus = (0.1, 0.17, 0.3, 0.6)
    best = {nm: max(((np.mean(list(fmean(f"mah_{nm}_tau{t:g}").values())), t) for t in taus))
            for nm in ("gauss", "t_nu3", "t_nu8", "t_nu20")}
    for nm in ("t_nu3", "t_nu8", "t_nu20"):
        r = row(f"mah_{nm}_tau{best[nm][1]:g}", f"mah_gauss_tau{best['gauss'][1]:g}")
        r["tau_best_outer_optimistic"] = dict(cand=best[nm][1], gauss=best["gauss"][1])
        rep["test2"][nm] = r
    rep["parity"]["mean"] = float(np.mean([rep["parity"][m]["regen_exact"] for m in MICE]))
    rep["fast_T2_1"] = fmean("T2_1")
    if fold == 0:
        assert abs(rep["parity"]["mean"] - 38.982) < 0.01, rep["parity"]["mean"]
    (OUT / f"phase0_t2_f{fold}.json").write_text(json.dumps(clean(rep), indent=1))
    log(f"T2 f{fold} part done")
    print(json.dumps(clean(rep), indent=1)[:6000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True)
    ap.add_argument("--fold", type=int, default=0)
    a = ap.parse_args()
    part_t3() if a.part == "t3" else part_t2(a.fold)
