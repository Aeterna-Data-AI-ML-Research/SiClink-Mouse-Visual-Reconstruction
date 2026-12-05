#!/usr/bin/env python3
"""EXP121_T3_BOOSTED_METRIC — Fold-0 MPS. Bidirectional full-bank 2,408-way residual-boosted metric encoder (5 seeds)."""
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
                                        kernel_t3, load_train, log, make_memo, retrieval_stats, util_t3, zg)
from siclink.exp121_core.metric import DEV, Metric, core_step, lda_precision, n_params, neighbour_targets
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
CACHE = ROOT / ".cache_tmp/exp121_t3_boosted"
OUT = RUNS / "exp121_t3_boosted"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (0, 1, 2, 3, 4)
EPOCH_GRID = (2, 3, 4, 6, 8, 12)
GAMMAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
TEMPS = (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0)
TAUS_SA = (0.05, 0.1, 0.2, 0.35, 0.6)
SMOKE = bool(int(os.environ.get("SMOKE", "0")))
G = 2408


def tens(x):
    return torch.from_numpy(np.ascontiguousarray(x)).to(DEV)


class Bank:
    """Train-only prototype bank + Σ⁻¹ LDA base for one mouse. Xtr: [3 sessions] of (G,R,D) train reps."""

    def __init__(self, Xtr, H, ink):
        self.R = Xtr[0].shape[1]
        self.H, self.hd, self.ink = H, torch.diagonal(H).clone()[:, None], ink
        self.A = tens(lda_precision(Xtr))
        self.X = [tens(x) for x in Xtr]
        self.S = [x.sum(1) for x in self.X]
        self.All = sum(self.S)
        self.M = [0.5 * s / self.R + 0.5 * self.All / (3 * self.R) for s in self.S]
        self.P = [H @ (m - m.mean(0)) + m.mean(0) for m in self.M]  # image-kernel KRR templates (γ=1), train trials only
        self.AP = [p @ self.A for p in self.P]
        self.bias = [0.5 * (ap * p).sum(1) for ap, p in zip(self.AP, self.P)]

    def loo(self, s, g, q):
        """KRR template of glyph g with the query trial removed from its own mean (exact rank-1 update of row g)."""
        m_loo = 0.5 * (self.S[s][g] - q) / (self.R - 1) + 0.5 * (self.All[g] - q) / (3 * self.R - 1)
        return self.P[s][g] - self.hd[g] * (self.M[s][g] - m_loo)

    def lz(self, s, q):
        L = q @ self.AP[s].T - self.bias[s]
        return (L - L.mean(1, keepdim=True)) / L.std(1, keepdim=True)


HP = dict(width=256, p_res=0.3, lr=1e-3, wd=5e-2)  # picked on the INNER split only (reps {0,1} → rep 2)


def train(bank, U_units, seed, epochs, nb, eval_at=(), eval_fn=None, shuffle_targets=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Metric(U_units, p_unit=0.25, width=HP["width"], p_res=HP["p_res"]).to(DEV)
    assert n_params(net) >= 300_000
    X = bank.X
    if shuffle_targets:  # negative control: break trial↔glyph mapping, rebuild the (meaningless) bank from it
        Xs = [x.cpu().numpy().copy() for x in X]
        for x in Xs:
            for r in range(x.shape[1]):
                x[:, r] = x[rng.permutation(G), r]
        bank = Bank(Xs, bank.H, bank.ink)
        X = bank.X
    steps = epochs * 3 * bank.R * int(np.ceil(G / 512))
    opt = torch.optim.AdamW(net.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=HP["lr"], total_steps=steps, pct_start=0.1)
    hist, evals = [], {}
    for ep in range(1, epochs + 1):
        net.train()
        tot, nb_ = 0.0, 0
        for k in rng.permutation(3 * bank.R):
            s, r = divmod(int(k), bank.R)
            perm = torch.from_numpy(rng.permutation(G)).to(DEV)
            for g in perm.split(512):
                q = X[s][g, r]
                loss = core_step(net, q, g, bank.P[s], bank.AP[s], bank.bias[s], bank.A, bank.loo(s, g, q), bank.ink, *nb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += float(loss.detach())
                nb_ += 1
        hist.append(tot / nb_)
        if ep in eval_at and eval_fn is not None:
            evals[ep] = eval_fn(net, bank)
    net.eval()
    return net, hist, evals, bank


@torch.no_grad()
def resid_scores(net, bank, queries):
    """Pure standalone metric logits scale·(qv@pv.T) for each session's queries [(G,D)] → (3,G,2408)."""
    net.eval()
    sc = net.log_scale.exp().clamp(max=40.0)
    return torch.stack([sc * net.qe(q) @ net.pe(bank.P[s], bank.ink).T for s, q in enumerate(queries)])


def zrow(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True)


@torch.no_grad()
def decode(logp, Ut):
    """Expected-utility decode of row log-scores (softmax rows) → predicted bank index."""
    return (torch.softmax(logp, -1) @ Ut.T).argmax(-1)


def fastu(Ut, pred):
    truth = torch.arange(G, device=pred.device).expand_as(pred)
    return float(Ut[pred, truth].mean())


def main():
    t0 = time.time()
    print("═" * 100 + "\nCORE TRAINING/SCORING LOOP (siclink/exp121_core/metric.py::core_step)\n" + "═" * 100)
    src = inspect.getsource(core_step)
    assert len(src.splitlines()) <= 35
    print(src)
    ctx = fold_ctx(0)
    ids, pix = ctx["ids"], ctx["pix"]
    assert ctx["train_sessions"] == ["session1", "session2", "session3"] and ctx["heldout_session"] == "session4"
    TRAIN_REPS, HELD_REP, INNER_TRAIN, INNER_VAL = [0, 1, 2], 3, [0, 1], 2
    assert HELD_REP not in TRAIN_REPS and INNER_VAL not in INNER_TRAIN and INNER_VAL in TRAIN_REPS
    assert set(ids.tolist()).isdisjoint(ctx["unseen"].tolist())
    U3 = util_t3(0)
    Ut = tens(U3)
    nb = neighbour_targets(U3)
    memo = make_memo("t3_f0_run1", [MASTER / "memo_t3_f0.npz"])
    kernel = kernel_t3(ctx)
    H = tens((kernel["K_tt"] @ kernel["K_inv"]).astype(np.float32))
    ink = pix[ids].reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32)
    ink -= ink.mean(0)
    ink = tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    from scripts.exp69_contrastive_retrieval import episodes

    rep = dict(experiment="EXP121_T3_BOOSTED_METRIC", fold=0, device=str(DEV), mice={}, gates={})
    Z, ZIN, BASE_IN, NEG, SHIP = {}, {}, {}, {}, {}
    for mouse in MICE:
        m = rep["mice"][mouse] = {}
        Uu = load_train(mouse, "session1")[0].shape[2]
        # ── INNER (strict): features/filters fit on reps {0,1}; train reps {0,1}; validate held-out inner repeat 2 ──
        Xi, _ = build_x10(mouse, ctx, INNER_TRAIN, "r01")
        Xi = [x.reshape(G, 4, -1) for x in Xi[:3]]  # session4 never touched in T3
        bank_i = Bank([x[:, INNER_TRAIN] for x in Xi], H, ink)
        qi = [tens(x[:, INNER_VAL]) for x in Xi]

        def inner_eval(net, bank):
            S = resid_scores(net, bank, qi)
            own = net.log_kappa.exp() * torch.stack([bank.lz(s, q) for s, q in enumerate(qi)]) + S
            return dict(boost_own_fast=fastu(Ut, decode(own, Ut)), sa_top1=float((S.argmax(-1) == torch.arange(G, device=DEV)).float().mean()))

        ck = CACHE / f"inner_{mouse}.pt"
        if ck.exists() and not SMOKE:
            blob = torch.load(ck, map_location="cpu", weights_only=False)
            ev, hist_i, Zi = blob["ev"], blob["hist"], blob["Z"].to(DEV)
        else:
            grid = EPOCH_GRID if not SMOKE else (1, 2)
            net_i, hist_i, ev, _ = train(bank_i, Uu, 100, max(grid), nb, eval_at=grid, eval_fn=inner_eval)
            e_star = max(ev, key=lambda e: ev[e]["boost_own_fast"])
            if e_star != max(grid):  # retrain to the locked epoch so the inner model matches the outer schedule
                net_i, _, _, _ = train(bank_i, Uu, 100, e_star, nb)
            Zi = zrow(resid_scores(net_i, bank_i, qi))
            if not SMOKE:
                torch.save(dict(ev=ev, hist=hist_i, Z=Zi.cpu()), ck)
        e_star = max(ev, key=lambda e: ev[e]["boost_own_fast"])
        assert hist_i[-1] < hist_i[0], "inner loss did not decrease"
        m.update(inner_epoch_evals=ev, epoch_star=e_star, epoch_boundary=bool(e_star in (min(ev), max(ev))),
                 inner_loss_first_last=[hist_i[0], hist_i[-1]], params=n_params(Metric(Uu, width=HP["width"], p_res=HP["p_res"])))
        log(f"{mouse} inner epoch lock E*={e_star} evals={ {k: round(v['boost_own_fast'], 3) for k, v in ev.items()} } params={m['params']:,}")
        ZIN[mouse] = Zi
        # inner L_base: stock exp50 Gaussian path built from reps {0,1} only, queries = inner repeat 2
        bp = CACHE / f"base_inner_{mouse}.npy"
        if bp.exists():
            BASE_IN[mouse] = tens(np.load(bp))
        else:
            raw = [load_train(mouse, s)[0][ids].astype(np.float32) for s in ctx["train_sessions"]]
            b = np.stack([b for _, _, b in episodes([x[:, INNER_TRAIN] for x in raw], [x[:, INNER_VAL:INNER_VAL + 1] for x in raw], kernel)])
            np.save(bp, b.astype(np.float32))
            BASE_IN[mouse] = tens(b.astype(np.float32))
        log(f"{mouse} inner base ready (fast={fastu(Ut, decode(torch.log(BASE_IN[mouse].clamp_min(1e-30)), Ut)):.3f})")
        # ── OUTER: features fit on reps {0,1,2}; 5 seeds at locked epoch; queries = held-out rep 3 (R=1) ──
        Xo, _ = build_x10(mouse, ctx, TRAIN_REPS, "r012")
        Xo = [x.reshape(G, 4, -1) for x in Xo[:3]]
        bank_o = Bank([x[:, TRAIN_REPS] for x in Xo], H, ink)
        assert sum(x.shape[0] * x.shape[1] for x in bank_o.X) == 21672
        qo = [tens(x[:, HELD_REP]) for x in Xo]
        zs, losses = [], []
        for seed in (SEEDS if not SMOKE else SEEDS[:1]):
            ck = CACHE / f"outer_{mouse}_s{seed}.pt"
            if ck.exists() and not SMOKE:
                blob = torch.load(ck, map_location="cpu", weights_only=False)
                net = Metric(Uu, width=HP["width"], p_res=HP["p_res"]).to(DEV)
                net.load_state_dict(blob["state"])
                net.eval()
                hist = blob["hist"]
            else:
                net, hist, _, _ = train(bank_o, Uu, seed, e_star, nb)
                if not SMOKE:
                    torch.save(dict(state=net.state_dict(), hist=hist), ck)
            assert hist[-1] < hist[0], "outer loss did not decrease"
            losses.append([hist[0], hist[-1]])
            zs.append(resid_scores(net, bank_o, qo))
            log(f"{mouse} outer seed {seed}: loss {hist[0]:.3f}→{hist[-1]:.3f}  ({(time.time() - t0) / 60:.1f} min)")
        S_ens = torch.stack(zs).mean(0)
        # Gate 3: row-permutation invariance of the standalone scorer
        perm = np.random.default_rng(0).permutation(G)
        a = resid_scores(net, bank_o, [qo[0][tens(perm)], qo[1], qo[2]])[0].cpu().numpy()
        b = resid_scores(net, bank_o, qo)[0].cpu().numpy()[perm]
        m["row_perm_err"] = float(np.abs(a - b).max())
        assert np.allclose(a, b, atol=1e-4), m["row_perm_err"]
        Z[mouse] = zrow(S_ens)
        m["outer_losses"] = losses
        m["standalone"] = retrieval_stats(S_ens.reshape(-1, G).cpu().numpy())
        # Gate 4: shuffled-target negative control (1 seed, same schedule)
        netn, _, _, bank_n = train(bank_o, Uu, 999, e_star, nb, shuffle_targets=True)
        NEG[mouse] = zrow(resid_scores(netn, bank_n, qo))
        z = np.load(MASTER / f"t3_f0_{mouse}.npz")
        SHIP[mouse] = dict(base=tens(z["base"]), revised=tens(z["revised"]))
        m["standalone"]["corr_DC_vs_shipped"] = corr_dc(Z[mouse].reshape(-1, G).cpu().numpy(),
                                                        np.log(np.maximum(z["revised"].reshape(-1, G), 1e-30)))
        log(f"{mouse} standalone {m['standalone']}")

    # ── strict nested lock of (τ_sa), (γ*,T*) and Temp_Only_Control T on the INNER repeat only ──
    outer_fold, tune_folds = "rep3", ["rep2_inner"]
    assert outer_fold not in tune_folds

    def inner_fast(fn):
        return float(np.mean([fastu(Ut, decode(fn(m), Ut)) for m in MICE]))

    lb = {m: torch.log(BASE_IN[m].clamp_min(1e-30)) for m in MICE}
    tau_sa = max(TAUS_SA, key=lambda t: inner_fast(lambda m: ZIN[m] / t))
    grid = {(g, T): inner_fast(lambda m: (lb[m] + g * ZIN[m]) / T) for g in GAMMAS for T in TEMPS}
    g_star, T_star = max(grid, key=grid.get)
    T_ctrl = max(TEMPS, key=lambda T: grid[(0.0, T)])
    rep["inner_lock"] = dict(tau_sa=tau_sa, gamma_star=g_star, T_star=T_star, T_ctrl=T_ctrl,
                             inner_fast_anchor=grid[(0.0, 1.0)], inner_fast_temp_ctrl=grid[(0.0, T_ctrl)],
                             inner_fast_boosted=grid[(g_star, T_star)],
                             boundary_saturation=dict(gamma=bool(g_star in (GAMMAS[0], GAMMAS[-1])),
                                                      T=bool(T_star in (TEMPS[0], TEMPS[-1])),
                                                      tau_sa=bool(tau_sa in (TAUS_SA[0], TAUS_SA[-1]))),
                             grid={f"g{g:g}_T{T:g}": v for (g, T), v in grid.items()})
    log(f"INNER LOCK γ*={g_star} T*={T_star} T_ctrl={T_ctrl} τ_sa={tau_sa} | inner fast anchor={grid[(0.0, 1.0)]:.3f} "
        f"temp_ctrl={grid[(0.0, T_ctrl)]:.3f} boosted={grid[(g_star, T_star)]:.3f}")

    # ── OUTER exact PNG (all 14,448 Fold-0 T3 trials) — standalone FIRST ──
    truth = np.tile(ids, 3)
    arms = {
        "standalone": lambda m: Z[m] / tau_sa,
        "negctrl_standalone": lambda m: NEG[m] / tau_sa,
        "base_anchor": lambda m: torch.log(SHIP[m]["base"].clamp_min(1e-30)),
        "base_temp_ctrl": lambda m: torch.log(SHIP[m]["base"].clamp_min(1e-30)) / T_ctrl,
        "base_boosted": lambda m: (torch.log(SHIP[m]["base"].clamp_min(1e-30)) + g_star * Z[m]) / T_star,
        "exp70_anchor_alpha0": lambda m: torch.log(SHIP[m]["revised"].clamp_min(1e-30)),
        "exp70_temp_ctrl": lambda m: torch.log(SHIP[m]["revised"].clamp_min(1e-30)) / T_ctrl,
        "exp70_fused": lambda m: (torch.log(SHIP[m]["revised"].clamp_min(1e-30)) + g_star * Z[m]) / T_star,
    }
    sc = {}
    for name, fn in arms.items():
        per = {}
        for m in MICE:
            pred = decode(fn(m), Ut).reshape(-1).cpu().numpy()
            per[m] = exact_png(ids[pred], truth, pix, memo)
            np.save(CACHE / f"pred_{name}_{m}.npy", pred)
        sc[name] = per
        log(f"EXACT {name:22s} m1={per['mice1'].mean():.4f} m2={per['mice2'].mean():.4f} mean={np.mean([per[x].mean() for x in MICE]):.4f}")
    arch = {m: np.load(RUNS / f"exp70_union_reranker/f0_{m}.npz")["score"].astype(np.float64) for m in MICE}
    cat = lambda d: np.concatenate([d[m] for m in MICE])

    def summ(name):
        return dict(m1=float(sc[name]["mice1"].mean()), m2=float(sc[name]["mice2"].mean()), mean=float(np.mean([sc[name][m].mean() for m in MICE])))

    def versus(a, b_scores):
        return dict(**zg(cat(sc[a]), cat(b_scores)), d_m1=float(sc[a]["mice1"].mean() - b_scores["mice1"].mean()),
                    d_m2=float(sc[a]["mice2"].mean() - b_scores["mice2"].mean()))

    rep["exact"] = {k: summ(k) for k in arms}
    rep["exact"]["exp70_archived_shipped"] = dict(m1=float(arch["mice1"].mean()), m2=float(arch["mice2"].mean()),
                                                  mean=float(np.mean([arch[m].mean() for m in MICE])))
    rep["delta"] = dict(
        fused_vs_archived_shipped=versus("exp70_fused", arch),
        fused_vs_regen_anchor=versus("exp70_fused", sc["exp70_anchor_alpha0"]),
        fused_vs_temp_ctrl=versus("exp70_fused", sc["exp70_temp_ctrl"]),
        temp_ctrl_vs_regen_anchor=versus("exp70_temp_ctrl", sc["exp70_anchor_alpha0"]),
        boosted_vs_base_anchor=versus("base_boosted", sc["base_anchor"]),
        boosted_vs_base_temp_ctrl=versus("base_boosted", sc["base_temp_ctrl"]),
        standalone_vs_archived_shipped=versus("standalone", arch),
    )
    # ORACLE (outer-tuned, fast utility only, NOT a gate): shows the ceiling of any γ on the outer fold
    orc = {f"g{g:g}": float(np.mean([fastu(Ut, decode(torch.log(SHIP[m]["revised"].clamp_min(1e-30)) + g * Z[m], Ut)) for m in MICE]))
           for g in GAMMAS}
    rep["oracle_outer_fast_gamma_sweep_NOT_A_GATE"] = orc
    d1, d2, d3 = rep["delta"]["fused_vs_archived_shipped"], rep["delta"]["fused_vs_temp_ctrl"], rep["delta"]["fused_vs_regen_anchor"]
    rep["gates"] = dict(
        negctrl_exact_PNG=rep["exact"]["negctrl_standalone"]["mean"], negctrl_pass=bool(rep["exact"]["negctrl_standalone"]["mean"] <= 14.5),
        row_perm_err=max(rep["mice"][m]["row_perm_err"] for m in MICE),
        beat_shipped=bool(d1["delta"] >= 0.80 and d1["z"] >= 3.0), beat_regen_anchor=bool(d3["delta"] >= 0.80 and d3["z"] >= 3.0),
        beat_temp_ctrl=bool(d2["delta"] >= 0.80 and d2["z"] >= 3.0),
        mouse_floor=bool(min(d3["d_m1"], d3["d_m2"]) >= -0.15),
    )
    g = rep["gates"]
    rep["verdict"] = "PASS_TO_STAGE3" if (g["beat_shipped"] and g["beat_regen_anchor"] and g["beat_temp_ctrl"] and g["mouse_floor"] and g["negctrl_pass"]) else "KILL"
    rep["wall_min"] = (time.time() - t0) / 60
    if not SMOKE:
        (OUT / "REPORT.json").write_text(json.dumps(clean(rep), indent=1))
    print(json.dumps(clean({k: rep[k] for k in ("inner_lock", "exact", "delta", "gates", "verdict", "wall_min")}), indent=1))
    assert g["negctrl_pass"], f"NEGATIVE CONTROL FAILED: {g['negctrl_exact_PNG']}"


if __name__ == "__main__":
    main()
