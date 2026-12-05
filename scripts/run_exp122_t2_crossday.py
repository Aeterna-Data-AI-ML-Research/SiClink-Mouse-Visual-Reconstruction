#!/usr/bin/env python3
"""EXP122_T2_CROSSDAY_BOOSTED — Fold-0 (held-out day s4) MPS. Cross-day invariant residual-boosted metric encoder."""
from __future__ import annotations

import inspect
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

from siclink.exp121_core.common import (MASTER, MICE, ROOT, RUNS, build_x10, clean, corr_dc, exact_png, fold_ctx,
                                        kernel_t2, load_train, log, make_memo, retrieval_stats, util_t2, zg)
from siclink.exp121_core.metric import DEV, Metric, core_step, n_params, neighbour_targets
from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead
from scripts.exp32_expected_ocf import posterior
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
FOLD = int(os.environ.get("FOLD", "0"))
CACHE = ROOT / f".cache_tmp/exp122_t2_crossday/f{FOLD}"
OUT = RUNS / "exp122_t2_crossday"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (0, 1, 2, 3, 4)
EPOCH_GRID = (5, 10, 20, 30, 45, 60)
GAMMAS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
TAUS = (0.12, 0.17, 0.24, 0.34)
TAUS_SA = (0.1, 0.17, 0.3, 0.5)
HP = dict(width=256, p_res=0.3, lr=1e-3, wd=5e-2, p_unit=0.30, gain_sd=0.25)
G = 2408


def tens(x):
    return torch.from_numpy(np.ascontiguousarray(x)).to(DEV)


def zrow(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True)


@torch.no_grad()
def posterior_t(score, temp):
    """torch replica of scripts.exp32_expected_ocf.posterior (Sinkhorn); used ONLY for inner grids."""
    x = score - score.mean(1, keepdim=True)
    x = x - x.mean(0)
    scale = max(float(torch.quantile(x.std(1, unbiased=False).cpu(), 0.5)) * temp, 1e-5)
    k = torch.exp(((x - x.max(1, keepdim=True).values) / scale).clamp(-60, 0))
    v = torch.ones(len(x), device=x.device)
    for _ in range(80):
        u = 1 / (k @ v).clamp_min(1e-30)
        v = 1 / (k.T @ u).clamp_min(1e-30)
        v = v / v.mean()
    p = k * v
    return p / p.sum(1, keepdim=True)


def fastu(Ut, pred):
    return float(Ut[pred, torch.arange(G, device=pred.device)].mean())


class Cfg:
    """One (target day ← source days) configuration. dead_p0.25 weights come from the TARGET day (unlabeled)."""

    def __init__(self, X, uw, target, sources, trainset, H):
        w = tens(np.repeat(uw.astype(np.float32), 10))
        Xw = {d: X[d] * w for d in set([target, *sources, *trainset])}
        res = torch.cat([(Xw[d] - Xw[d].mean(1, keepdim=True)).reshape(-1, w.numel()) for d in trainset]) * (4 / 3) ** 0.5
        Sw = res.T @ res / len(res)
        dm = torch.stack([Xw[d].mean(1) for d in trainset])
        dr = (dm - dm.mean(0)).reshape(-1, w.numel())
        C = Sw / 4 + dr.T @ dr / (len(dr) - G)  # Σ_within/R_query + Σ_day_drift (train days only)
        C = 0.6 * C + 0.4 * torch.diag(torch.diagonal(C)) + 0.03 * torch.diagonal(C).mean() * torch.eye(len(C), device=DEV)
        self.A = torch.linalg.inv(C.cpu().double()).float().to(DEV)
        M = torch.stack([Xw[d].mean(1) for d in sources]).mean(0)
        self.P = H @ (M - M.mean(0)) + M.mean(0)  # image-kernel KRR templates from SOURCE days only
        self.AP = self.P @ self.A
        self.bias = 0.5 * (self.AP * self.P).sum(1)
        self.Q = Xw[target]
        self.target, self.sources = target, sources
        assert target not in sources

    def lz(self):
        L = self.Q.mean(1) @ self.AP.T - self.bias
        return (L - L.mean(1, keepdim=True)) / L.std(1, keepdim=True)


def train(cfgs, U_units, seed, epochs, ink, nb, eval_at=(), eval_fn=None, shuffle_targets=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Metric(U_units, p_unit=HP["p_unit"], gain_sd=HP["gain_sd"], width=HP["width"], p_res=HP["p_res"]).to(DEV)
    assert n_params(net) >= 300_000
    steps = epochs * len(cfgs) * int(np.ceil(G / 512))
    opt = torch.optim.AdamW(net.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=HP["lr"], total_steps=steps, pct_start=0.1)
    shuf = {id(c): torch.from_numpy(rng.permutation(G)).to(DEV) for c in cfgs} if shuffle_targets else None
    hist, evals = [], {}
    for ep in range(1, epochs + 1):
        net.train()
        tot, n = 0.0, 0
        for ci in rng.permutation(len(cfgs)):
            c = cfgs[int(ci)]
            for g in torch.from_numpy(rng.permutation(G)).to(DEV).split(512):
                rows = shuf[id(c)][g] if shuffle_targets else g  # negctrl: target-day trials mapped to wrong glyphs
                reps = rng.permutation(4)[: (4 if rng.random() < 0.5 else 3)]
                q = c.Q[rows][:, tens(reps)].mean(1)  # R=4 (or 3) repeat-mean query from the pseudo-target day
                loss = core_step(net, q, g, c.P, c.AP, c.bias, c.A, c.P[g], ink, *nb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += float(loss.detach())
                n += 1
        hist.append(tot / n)
        if ep in eval_at and eval_fn is not None:
            evals[ep] = eval_fn(net)
    net.eval()
    return net, hist, evals


@torch.no_grad()
def resid(net, c, ink, Q=None):
    net.eval()
    q = (c.Q if Q is None else Q).mean(1)
    return net.log_scale.exp().clamp(max=40.0) * net.qe(q) @ net.pe(c.P, ink).T


def main():
    t0 = time.time()
    print("═" * 100 + "\nCORE TRAINING/SCORING LOOP (siclink/exp121_core/metric.py::core_step; q = target-day repeat-mean, "
          "P = source-day KRR bank)\n" + "═" * 100)
    src = inspect.getsource(core_step)
    assert len(src.splitlines()) <= 35
    print(src)
    ctx = fold_ctx(FOLD)
    ids, pix = ctx["ids"], ctx["pix"]
    held = ctx["heldout_session"]
    train_sessions = ctx["train_sessions"]
    assert held not in train_sessions and len(train_sessions) == 3
    if FOLD == 0:
        assert held == "session4" and "session4" not in train_sessions
    U2 = util_t2(FOLD)
    Ut = tens(U2)
    nb = neighbour_targets(U2)
    memo = make_memo(f"t2_f{FOLD}_run2", [MASTER / f"memo_t2_f{FOLD}.npz"])
    kernel = kernel_t2(FOLD)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    rep = dict(experiment="EXP122_T2_CROSSDAY_BOOSTED", fold=FOLD, heldout=held, device=str(DEV), hp=HP, mice={},
               phase0_transfer_denoise_used=False)
    ZO, NEG, ZIN, LIN, LB = {}, {}, {}, {}, {}
    for mouse in MICE:
        m = rep["mice"][mouse] = {}
        X, _ = build_x10(mouse, ctx, [0, 1, 2, 3], "r0123")
        X = [x.reshape(G, 4, -1) for x in X]
        sd = [x.std((0, 1)) for x in X]  # label-free per-day single-trial scale harmonisation
        ref = np.mean(sd[:3], 0)
        X = [tens((x / np.maximum(s, 1e-6) * ref).astype(np.float32)) for x, s in zip(X, sd)]
        Uu = X[0].shape[-1] // 10
        uw = [unit_w_dead(split_half_reliability(load_train(mouse, s)[0][ids].astype(np.float32)), 0.25)
              for s in [*train_sessions, held]]
        # ── INNER 3-day LODO (s4 never used): val day v; train on the two remaining days (both directions) ──
        ck = CACHE / f"inner_{mouse}.pt"
        if ck.exists():
            blob = torch.load(ck, map_location="cpu", weights_only=False)
            ev_all, Zi, hist_i = blob["ev"], blob["Z"].to(DEV), blob["hist"]
            e_star = blob["e_star"]
        else:
            ev_all, inner = {}, []
            for v in range(3):
                a, b = [d for d in range(3) if d != v]
                assert v not in (a, b) and 3 not in (a, b, v)
                cfgs = [Cfg(X, uw[a], a, [b], [a, b], H), Cfg(X, uw[b], b, [a], [a, b], H)]
                cv = Cfg(X, uw[v], v, [a, b], [a, b], H)

                def ev(net, cv=cv):
                    own = net.log_kappa.exp() * cv.lz() + resid(net, cv, ink)
                    return fastu(Ut, (torch.softmax(own, -1) @ Ut.T).argmax(-1))

                _, hist_i, evs = train(cfgs, Uu, 100 + v, max(EPOCH_GRID), ink, nb, eval_at=EPOCH_GRID, eval_fn=ev)
                assert hist_i[-1] < hist_i[0]
                ev_all[v] = evs
                inner.append((cfgs, cv))
            mean_ev = {e: float(np.mean([ev_all[v][e] for v in range(3)])) for e in EPOCH_GRID}
            e_star = max(mean_ev, key=mean_ev.get)
            Zi = []
            for v, (cfgs, cv) in enumerate(inner):  # retrain each inner fold to the locked epoch
                net, _, _ = train(cfgs, Uu, 100 + v, e_star, ink, nb)
                Zi.append(zrow(resid(net, cv, ink)))
            Zi = torch.stack(Zi)
            torch.save(dict(ev=ev_all, Z=Zi.cpu(), hist=hist_i, e_star=e_star), ck)
            del inner
        mean_ev = {e: float(np.mean([ev_all[v][e] for v in range(3)])) for e in EPOCH_GRID}
        m.update(inner_epoch_evals=mean_ev, epoch_star=e_star, epoch_boundary=bool(e_star in (EPOCH_GRID[0], EPOCH_GRID[-1])),
                 inner_loss_first_last=[hist_i[0], hist_i[-1]])
        log(f"{mouse} inner LODO epoch lock E*={e_star} {mean_ev}")
        ZIN[mouse] = Zi
        LIN[mouse] = torch.stack([tens(np.load(MASTER / f"t2_inner_f{FOLD}_{mouse}_v{v}.npy")) for v in range(3)])
        # ── OUTER: train on 3-day LODO over s1..s3 (all 4 repeats); test target = held-out day ──
        cfgs = [Cfg(X, uw[d], d, [s for s in range(3) if s != d], [0, 1, 2], H) for d in range(3)]
        ct = Cfg(X, uw[3], 3, [0, 1, 2], [0, 1, 2], H)
        assert all(3 not in c.sources and c.target != 3 for c in cfgs)
        S, losses = [], []
        for seed in SEEDS:
            ck = CACHE / f"outer_{mouse}_s{seed}.pt"
            if ck.exists():
                blob = torch.load(ck, map_location="cpu", weights_only=False)
                net = Metric(Uu, p_unit=HP["p_unit"], gain_sd=HP["gain_sd"], width=HP["width"], p_res=HP["p_res"]).to(DEV)
                net.load_state_dict(blob["state"])
                net.eval()
                hist = blob["hist"]
            else:
                net, hist, _ = train(cfgs, Uu, seed, e_star, ink, nb)
                torch.save(dict(state=net.state_dict(), hist=hist), ck)
            assert hist[-1] < hist[0], "outer loss did not decrease"
            losses.append([hist[0], hist[-1]])
            S.append(resid(net, ct, ink))
        S = torch.stack(S).mean(0)
        perm = np.random.default_rng(0).permutation(G)
        a = resid(net, ct, ink, Q=ct.Q[tens(perm)]).cpu().numpy()
        b = resid(net, ct, ink).cpu().numpy()[perm]
        m["row_perm_err"] = float(np.abs(a - b).max())
        assert np.allclose(a, b, atol=1e-4), m["row_perm_err"]
        netn, _, _ = train(cfgs, Uu, 999, e_star, ink, nb, shuffle_targets=True)
        NEG[mouse] = zrow(resid(netn, ct, ink)).cpu().numpy()
        ZO[mouse] = zrow(S).cpu().numpy()
        LB[mouse] = np.load(MASTER / f"t2_f{FOLD}_{mouse}.npz")["L_base"]
        m.update(params=n_params(net), outer_losses=losses, standalone=retrieval_stats(S.cpu().numpy()),
                 lda_base=retrieval_stats(ct.lz().cpu().numpy()), shipped_base=retrieval_stats(LB[mouse]))
        m["standalone"]["corr_DC_vs_shipped"] = corr_dc(ZO[mouse], LB[mouse])
        log(f"{mouse} outer done ({(time.time() - t0) / 60:.1f} min) standalone={m['standalone']} | T2_1 base={m['shipped_base']}")

    # ── strict nested lock on inner LODO folds only ──
    outer_fold, tune_folds = held, [train_sessions[v] for v in range(3)]
    assert outer_fold not in tune_folds

    def inner_fast(fn):
        return float(np.mean([fastu(Ut, (fn(m, v) @ Ut.T).argmax(-1)) for m in MICE for v in range(3)]))

    def fuse(L, z, g):  # == add_evidence(L, z, g) for row-standardised z
        return L + g * z * L.std(1, keepdim=True)

    tau_sa = max(TAUS_SA, key=lambda t: inner_fast(lambda m, v: posterior_t(ZIN[m][v], t)))
    grid = {(g, t): inner_fast(lambda m, v: posterior_t(fuse(LIN[m][v], ZIN[m][v], g), t)) for g in GAMMAS for t in TAUS}
    g_star, t_star = max(grid, key=grid.get)
    t_ctrl = max(TAUS, key=lambda t: grid[(0.0, t)])
    rep["inner_lock"] = dict(tau_sa=tau_sa, gamma_star=g_star, tau_star=t_star, tau_ctrl=t_ctrl,
                             inner_fast_anchor=grid[(0.0, 0.17)], inner_fast_temp_ctrl=grid[(0.0, t_ctrl)],
                             inner_fast_boosted=grid[(g_star, t_star)],
                             boundary_saturation=dict(gamma=bool(g_star in (GAMMAS[0], GAMMAS[-1])), tau=bool(t_star in (TAUS[0], TAUS[-1])),
                                                      tau_sa=bool(tau_sa in (TAUS_SA[0], TAUS_SA[-1]))),
                             grid={f"g{g:g}_t{t:g}": v for (g, t), v in grid.items()},
                             note="inner L_base = T2_1 locked logits on 2 source days without matcher; features/GEVP fit on s1..s3 (incl. inner val day)")
    log(f"INNER LOCK γ*={g_star} τ*={t_star} τ_ctrl={t_ctrl} τ_sa={tau_sa} | anchor={grid[(0.0, 0.17)]:.3f} "
        f"temp_ctrl={grid[(0.0, t_ctrl)]:.3f} boosted={grid[(g_star, t_star)]:.3f}")

    # ── OUTER exact PNG on the held-out day (2 × 2,408 = 4,816 queries) — standalone FIRST ──
    from scripts.exp32_gaussian import add_evidence

    arms = {
        "standalone": lambda m: (ZO[m], tau_sa),
        "negctrl_standalone": lambda m: (NEG[m], tau_sa),
        "T2_1_anchor_alpha0": lambda m: (LB[m], 0.17),
        "T2_1_temp_ctrl": lambda m: (LB[m], t_ctrl),
        "T2_1_boosted": lambda m: (add_evidence(LB[m], ZO[m], g_star).astype(np.float32), t_star),
    }
    sc = {}
    for name, fn in arms.items():
        per = {}
        for m in MICE:
            L, tau = fn(m)
            pred = (posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)
            per[m] = exact_png(ids[pred], ids, pix, memo)
            np.save(CACHE / f"pred_{name}_{m}.npy", pred)
        sc[name] = per
        log(f"EXACT {name:20s} m1={per['mice1'].mean():.4f} m2={per['mice2'].mean():.4f} mean={np.mean([per[x].mean() for x in MICE]):.4f}")
    cat = lambda d: np.concatenate([d[m] for m in MICE])
    summ = lambda k: dict(m1=float(sc[k]["mice1"].mean()), m2=float(sc[k]["mice2"].mean()), mean=float(np.mean([sc[k][m].mean() for m in MICE])))
    vs = lambda a, b: dict(**zg(cat(sc[a]), cat(sc[b])), d_m1=float(sc[a]["mice1"].mean() - sc[b]["mice1"].mean()),
                           d_m2=float(sc[a]["mice2"].mean() - sc[b]["mice2"].mean()))
    rep["exact"] = {k: summ(k) for k in arms}
    pre = json.loads((RUNS / "exp96_session_native/REPORT_exp96.json").read_text())["preflight"]["T2_1"]["per_day"]
    key = {0: "s4_f0", 1: "s3_f1", 2: "s2_f2", 3: "s1_f3"}[FOLD]
    for m_, k_ in (("mice1", "m1"), ("mice2", "m2")):
        assert abs(rep["exact"]["T2_1_anchor_alpha0"][k_] - pre[key][m_]["t21"]) < 1e-6, "α=0 anchor parity FAILED"
    rep["delta"] = dict(boosted_vs_T2_1=vs("T2_1_boosted", "T2_1_anchor_alpha0"), boosted_vs_temp_ctrl=vs("T2_1_boosted", "T2_1_temp_ctrl"),
                        temp_ctrl_vs_T2_1=vs("T2_1_temp_ctrl", "T2_1_anchor_alpha0"), standalone_vs_T2_1=vs("standalone", "T2_1_anchor_alpha0"))
    rep["oracle_outer_fast_gamma_sweep_NOT_A_GATE"] = {
        f"g{g:g}": float(np.mean([U2[(posterior(add_evidence(LB[m], ZO[m], g).astype(np.float32), 0.17) @ U2.T).argmax(1), np.arange(G)].mean()
                                  for m in MICE])) for g in GAMMAS}
    d1, d2 = rep["delta"]["boosted_vs_T2_1"], rep["delta"]["boosted_vs_temp_ctrl"]
    g = rep["gates"] = dict(
        negctrl_exact_PNG=rep["exact"]["negctrl_standalone"]["mean"], negctrl_pass=bool(rep["exact"]["negctrl_standalone"]["mean"] <= 14.5),
        row_perm_err=max(rep["mice"][m]["row_perm_err"] for m in MICE),
        beat_shipped=bool(d1["delta"] >= 0.80 and d1["z"] >= 3.0), beat_temp_ctrl=bool(d2["delta"] >= 0.80 and d2["z"] >= 3.0),
        mouse_floor=bool(min(d1["d_m1"], d1["d_m2"]) >= -0.15))
    rep["verdict"] = "PASS_TO_STAGE3" if (g["beat_shipped"] and g["beat_temp_ctrl"] and g["mouse_floor"] and g["negctrl_pass"]) else "KILL"
    rep["wall_min"] = (time.time() - t0) / 60
    (OUT / f"REPORT_f{FOLD}.json").write_text(json.dumps(clean(rep), indent=1))
    print(json.dumps(clean({k: rep[k] for k in ("inner_lock", "exact", "delta", "oracle_outer_fast_gamma_sweep_NOT_A_GATE", "gates", "verdict", "wall_min")}), indent=1))
    assert g["negctrl_pass"], f"NEGATIVE CONTROL FAILED: {g['negctrl_exact_PNG']}"


if __name__ == "__main__":
    main()
