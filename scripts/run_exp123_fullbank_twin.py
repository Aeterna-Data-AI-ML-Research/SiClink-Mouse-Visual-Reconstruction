#!/usr/bin/env python3
"""EXP123_FULLBANK_CONTRASTIVE_TWIN — Fold-0 MPS. EXP112 SharedV1Core + M_hat twin upgraded to full-bank 2,408-way
hard-negative L_GenCE_R1 (Σ⁻¹-whitened), 10·U targets (9·U aligned + 1·U ISI bursts), Σ_day_drift on T2."""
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
import torch.nn.functional as F
from torch import nn

from siclink.exp121_core.common import (MASTER, MICE, ROOT, RUNS, build_x10, clean, corr_dc, exact_png, fold_ctx,
                                        kernel_t2, kernel_t3, load_train, log, make_memo, retrieval_stats, util_t2, util_t3, zg)
from siclink.exp121_core.metric import DEV
from siclink.exp109_e2e_v1_twin.features import sta_masks_12
from siclink.exp110_sigmainv_twin.whiten import build_sigma_whiten
from siclink.exp112_aligned9u_twin.model import JointMultiMouseTwin9U
from siclink.exp95_s1.hooks import split_half_reliability, unit_w_dead
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import add_evidence
from scripts.run_exp121_t3_boosted import Bank, decode, tens, zrow
from scripts.run_exp122_t2_crossday import Cfg, posterior_t
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
CACHE = ROOT / ".cache_tmp/exp123_fullbank_twin"
OUT = RUNS / "exp123_fullbank_twin"
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
G, BATCH, W_CE = 2408, 128, 0.20
MAX_EP, EVERY = int(os.environ.get("MAX_EP", "40")), 5
GAMMAS_T3 = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
TEMPS = (0.7, 0.85, 1.0, 1.2, 1.5)
TAUS_SA3 = (0.05, 0.1, 0.2, 0.35, 0.6)
GAMMAS_T2 = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75)
TAUS2 = (0.12, 0.17, 0.24, 0.34)
TAUS_SA2 = (0.1, 0.17, 0.3, 0.5)


def core_step(model, xb, ix, Yn, Ytr, W, bank_w, log_s):
    """Jointly interleaved mice1+mice2 step: Σ⁻¹-whitened MSE + FULL-BANK 2,408-way hard-negative GenCE_R1.
    bank_w[m]: (2408,D) whitened predicted templates of ALL glyphs (memory bank); batch rows carry gradient."""
    preds = model(xb + 0.05 * torch.randn_like(xb))                        # shared V1 core, both mice per step
    loss = 0.0
    for m, p, ro in zip(MICE, preds, (model.readout_m1, model.readout_m2)):
        B = len(ix)
        mu_w = p.reshape(B, -1) @ W[m]                                      # predicted single-glyph template, whitened
        ym_w = Yn[m][ix] @ W[m]
        t = torch.randint(0, Ytr[m].shape[1], (B,), device=xb.device)
        yr_w = Ytr[m][ix, t] @ W[m]                                         # ONE real single trial (R=1) of the true glyph
        bank = bank_w[m].clone()
        bank[ix] = mu_w                                                     # fresh (grad) rows; 2,408 − B stale hard negatives
        L = yr_w @ bank.T - 0.5 * (bank**2).sum(1)[None]                    # exact Gaussian LL up to a row constant
        ce = F.cross_entropy(L * log_s[m].exp().clamp(0.02, 2.0), ix)       # 2,408-way GenCE_R1
        loss = loss + ((mu_w - ym_w) ** 2).mean() + W_CE * ce + ro.reg_M()
        bank_w[m][ix] = mu_w.detach()
    return loss


@torch.no_grad()
def predict(model, Xt):
    model.eval()
    o1, o2 = [], []
    for i in range(0, len(Xt), 256):
        a, b = model(Xt[i:i + 256])
        o1.append(a.reshape(len(a), -1))
        o2.append(b.reshape(len(b), -1))
    return dict(mice1=torch.cat(o1), mice2=torch.cat(o2))


def train_twin(Xt, Ymean, Ytrials, seed, epochs, monitor=None, shuffle=False):
    """Ymean[m]: (G,U,10) train-trial mean; Ytrials[m]: (G,n,D). All statistics from the passed (train-only) trials."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if shuffle:  # negative control: image ↔ response mapping destroyed
        perm = rng.permutation(G)
        Ymean = {m: Ymean[m][perm] for m in MICE}
        Ytrials = {m: Ytrials[m][perm] for m in MICE}
    st, Yn, Ytr, W = {}, {}, {}, {}
    for m in MICE:
        mu, sd = Ymean[m].mean(0), np.maximum(Ymean[m].std(0), 1e-3)
        st[m] = (mu.reshape(-1).astype(np.float32), sd.reshape(-1).astype(np.float32))
        Yn[m] = tens(((Ymean[m] - mu) / sd).reshape(G, -1).astype(np.float32))
        ytn = ((Ytrials[m] - st[m][0]) / st[m][1]).astype(np.float32)
        W[m] = tens(build_sigma_whiten(ytn)[1].astype(np.float32))
        Ytr[m] = tens(ytn)
    model = JointMultiMouseTwin9U(Ymean["mice1"].shape[1], Ymean["mice2"].shape[1], T=10, R=6).to(DEV)
    assert not any(isinstance(x, nn.modules.batchnorm._BatchNorm) for x in model.modules())
    Xnp = Xt.cpu().numpy()
    model.init_sta(sta_masks_12(Xnp, Ymean["mice1"], np.arange(G)), sta_masks_12(Xnp, Ymean["mice2"], np.arange(G)))
    log_s = {m: nn.Parameter(torch.zeros((), device=DEV)) for m in MICE}
    with torch.no_grad():
        pr = predict(model, Xt)
        for m in MICE:
            mw = pr[m] @ W[m]
            L = (Ytr[m][:256, 0] @ W[m]) @ mw.T - 0.5 * (mw**2).sum(1)[None]
            log_s[m].copy_(torch.log(1.5 / L.std().clamp_min(1e-3)))
    opt = torch.optim.AdamW(list(model.parameters()) + list(log_s.values()), lr=2.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist, curve, snaps = [], [], {}
    for ep in range(1, epochs + 1):
        pr = predict(model, Xt)
        bank_w = {m: pr[m] @ W[m] for m in MICE}  # refresh the full memory bank every epoch
        model.train()
        tot, n = 0.0, 0
        order = rng.permutation(G)
        for i in range(0, G - 7, BATCH):
            ix = torch.from_numpy(order[i:i + BATCH]).to(DEV)
            loss = core_step(model, Xt[ix], ix, Yn, Ytr, W, bank_w, log_s)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            n += 1
        sched.step()
        hist.append(tot / n)
        if monitor is not None and (ep % EVERY == 0 or ep == epochs):
            T = templates(model, Xt, st)
            mt = monitor(T)
            curve.append(dict(ep=ep, loss=hist[-1], **mt))
            snaps[ep] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            log(f"  ep{ep}/{epochs} loss={hist[-1]:.4f} {mt}")
    return model, st, hist, curve, snaps


@torch.no_grad()
def templates(model, Xt, st):
    pr = predict(model, Xt)
    return {m: pr[m] * tens(st[m][1]) + tens(st[m][0]) for m in MICE}  # de-standardised M_hat (G,D), zero KRR


def lda(q, T, A):
    TA = T @ A
    L = q @ TA.T - 0.5 * (TA * T).sum(1)[None]
    return L


def r20(L):
    truth = torch.arange(len(L), device=L.device)
    return float(((L > L[truth, truth][:, None]).sum(1) < 20).float().mean() * 100)


def main():
    t0 = time.time()
    print("═" * 100 + "\nCORE TRAINING LOOP (scripts/run_exp123_fullbank_twin.py::core_step)\n" + "═" * 100)
    src = inspect.getsource(core_step)
    assert len(src.splitlines()) <= 35
    print(src)
    ctx = fold_ctx(0)
    ids, pix = ctx["ids"], ctx["pix"]
    assert ctx["train_sessions"] == ["session1", "session2", "session3"] and ctx["heldout_session"] == "session4"
    TRAIN_REPS, HELD_REP = [0, 1, 2], 3
    assert HELD_REP not in TRAIN_REPS
    Xt = tens(np.load(ROOT / ".cache_tmp/exp109_e2e_v1_twin/X_img_f0.npz")["X"])
    assert Xt.shape[0] == G
    U3, U2 = util_t3(0), util_t2(0)
    Ut3, Ut2 = tens(U3), tens(U2)
    k3, k2 = kernel_t3(ctx), kernel_t2(0)
    H3 = tens((k3["K_tt"] @ k3["K_inv"]).astype(np.float32))
    H2 = tens((k2["K_tt"] @ k2["K_inv"]).astype(np.float32))
    memo3 = make_memo("t3_f0_run3", [MASTER / "memo_t3_f0_run1.npz"])
    memo2 = make_memo("t2_f0_run3", [MASTER / "memo_t2_f0_run2.npz"])
    rep = dict(experiment="EXP123_FULLBANK_CONTRASTIVE_TWIN", fold=0, device=str(DEV), w_ce=W_CE, batch=BATCH)

    def feats(tag, reps):
        out, uw = {}, {}
        for m in MICE:
            X, _ = build_x10(m, ctx, reps, tag)
            out[m] = [x.reshape(G, 4, -1) for x in X]
            uw[m] = [unit_w_dead(split_half_reliability(load_train(m, s)[0][ids].astype(np.float32)), 0.25)
                     for s in [*ctx["train_sessions"], ctx["heldout_session"]]]
        return out, uw

    def harmon(X):  # label-free per-day scale harmonisation (as EXP122)
        sd = [x.std((0, 1)) for x in X]
        ref = np.mean(sd[:3], 0)
        return [tens((x / np.maximum(s, 1e-6) * ref).astype(np.float32)) for x, s in zip(X, sd)]

    # ═════════ STAGE A (inner lock): train s1,s3 reps{0,1}; hold rep 2 (T3) and day s2 (T2). s4/rep3 untouched ═════════
    Fi, uw = feats("r01", [0, 1])
    SA_SESS, SA_REPS, SA_HOLD_DAY, SA_HOLD_REP = [0, 2], [0, 1], 1, 2
    assert SA_HOLD_DAY not in SA_SESS and SA_HOLD_REP not in SA_REPS and 3 not in SA_SESS
    YmA = {m: np.concatenate([Fi[m][s][:, SA_REPS] for s in SA_SESS], 1).mean(1).reshape(G, -1, 10) for m in MICE}
    YtA = {m: np.concatenate([Fi[m][s][:, SA_REPS] for s in SA_SESS], 1) for m in MICE}
    bank_i = {m: Bank([x[:, SA_REPS] for x in Fi[m][:3]], H3, None) for m in MICE}
    cfg_i = {m: Cfg(harmon(Fi[m]), uw[m][SA_HOLD_DAY], SA_HOLD_DAY, SA_SESS, SA_SESS, H2) for m in MICE}
    wI = {m: tens(np.repeat(uw[m][SA_HOLD_DAY].astype(np.float32), 10)) for m in MICE}
    qi3 = {m: [tens(Fi[m][s][:, SA_HOLD_REP]) for s in SA_SESS] for m in MICE}

    def inner_logits(T):
        L3 = {m: torch.stack([lda(q, T[m], bank_i[m].A) for q in qi3[m]]) for m in MICE}
        L2 = {m: lda(cfg_i[m].Q.mean(1), T[m] * wI[m], cfg_i[m].A) for m in MICE}
        return L3, L2

    def monitor(T):
        L3, L2 = inner_logits(T)
        return dict(T3_R20_m1=float(np.mean([r20(x) for x in L3["mice1"]])), T3_R20_m2=float(np.mean([r20(x) for x in L3["mice2"]])),
                    T2_R20_m1=r20(L2["mice1"]), T2_R20_m2=r20(L2["mice2"]))

    ck = CACHE / "stage_a.pt"
    if ck.exists():
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        curve, e_star, TA, histA = blob["curve"], blob["e_star"], {m: blob["T"][m].to(DEV) for m in MICE}, blob["hist"]
    else:
        model, st, histA, curve, snaps = train_twin(Xt, YmA, YtA, 123, MAX_EP, monitor=monitor)
        e_star = max(curve, key=lambda c: c["T3_R20_m1"] + c["T3_R20_m2"] + c["T2_R20_m1"] + c["T2_R20_m2"])["ep"]
        model.load_state_dict(snaps[e_star])
        TA = templates(model, Xt, st)
        torch.save(dict(curve=curve, e_star=e_star, T={m: TA[m].cpu() for m in MICE}, hist=histA), ck)
        rep["params"] = int(model.n_params())
        del snaps
    assert histA[-1] < histA[0], "stage A loss did not decrease"
    grid_eps = [c["ep"] for c in curve]
    rep.update(stage_a_curve=curve, epoch_star=e_star, epoch_boundary=bool(e_star in (grid_eps[0], grid_eps[-1])),
               stage_a_loss_first_last=[histA[0], histA[-1]])
    log(f"STAGE A lock E*={e_star} ({(time.time() - t0) / 60:.1f} min)")
    L3i, L2i = inner_logits(TA)
    Z3i = {m: zrow(L3i[m]) for m in MICE}
    Z2i = {m: zrow(L2i[m]) for m in MICE}
    B3i = {m: tens(np.load(ROOT / f".cache_tmp/exp121_t3_boosted/base_inner_{m}.npy")[SA_SESS]) for m in MICE}
    B2i = {m: tens(np.load(MASTER / f"t2_inner_f0_{m}_v{SA_HOLD_DAY}.npy")) for m in MICE}
    outer_fold, tune_folds = ("rep3", "session4"), [("rep2", "s1,s3"), ("session2",)]
    assert outer_fold not in tune_folds
    f3 = lambda fn: float(np.mean([float(Ut3[decode(fn(m), Ut3), torch.arange(G, device=DEV).expand(2, G)].mean()) for m in MICE]))
    f2 = lambda fn: float(np.mean([float(Ut2[(fn(m) @ Ut2.T).argmax(-1), torch.arange(G, device=DEV)].mean()) for m in MICE]))
    lb3 = {m: torch.log(B3i[m].clamp_min(1e-30)) for m in MICE}
    tau_sa3 = max(TAUS_SA3, key=lambda t: f3(lambda m: Z3i[m] / t))
    g3 = {(g, T): f3(lambda m: (lb3[m] + g * Z3i[m]) / T) for g in GAMMAS_T3 for T in TEMPS}
    g3s, T3s = max(g3, key=g3.get)
    T3c = max(TEMPS, key=lambda T: g3[(0.0, T)])
    fuse = lambda L, z, g: L + g * z * L.std(1, keepdim=True)
    tau_sa2 = max(TAUS_SA2, key=lambda t: f2(lambda m: posterior_t(Z2i[m], t)))
    g2 = {(g, t): f2(lambda m: posterior_t(fuse(B2i[m], Z2i[m], g), t)) for g in GAMMAS_T2 for t in TAUS2}
    g2s, t2s = max(g2, key=g2.get)
    t2c = max(TAUS2, key=lambda t: g2[(0.0, t)])
    rep["inner_lock"] = dict(
        T3=dict(tau_sa=tau_sa3, gamma_star=g3s, T_star=T3s, T_ctrl=T3c, anchor=g3[(0.0, 1.0)], temp_ctrl=g3[(0.0, T3c)], fused=g3[(g3s, T3s)],
                boundary=dict(gamma=bool(g3s in (GAMMAS_T3[0], GAMMAS_T3[-1])), T=bool(T3s in (TEMPS[0], TEMPS[-1])))),
        T2=dict(tau_sa=tau_sa2, gamma_star=g2s, tau_star=t2s, tau_ctrl=t2c, anchor=g2[(0.0, 0.17)], temp_ctrl=g2[(0.0, t2c)], fused=g2[(g2s, t2s)],
                boundary=dict(gamma=bool(g2s in (GAMMAS_T2[0], GAMMAS_T2[-1])), tau=bool(t2s in (TAUS2[0], TAUS2[-1])))))
    log(f"INNER LOCK {rep['inner_lock']}")
    del bank_i, cfg_i, Fi

    # ═════════ STAGE B (outer): train s1..s3 reps{0,1,2} at E*; evaluate rep 3 (T3, R=1) and day s4 (T2) ═════════
    Fo, uw = feats("r012", TRAIN_REPS)
    YmB = {m: np.concatenate([Fo[m][s][:, TRAIN_REPS] for s in range(3)], 1).mean(1).reshape(G, -1, 10) for m in MICE}
    YtB = {m: np.concatenate([Fo[m][s][:, TRAIN_REPS] for s in range(3)], 1) for m in MICE}
    assert all(YtB[m].shape[:2] == (G, 9) for m in MICE)  # 21,672 single trials / mouse
    ck = CACHE / "stage_b.pt"
    if ck.exists():
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        TB, TN, histB = {m: blob["T"][m].to(DEV) for m in MICE}, {m: blob["TN"][m].to(DEV) for m in MICE}, blob["hist"]
    else:
        model, st, histB, _, _ = train_twin(Xt, YmB, YtB, 123, e_star)
        TB = templates(model, Xt, st)
        rep["params"] = int(model.n_params())
        log(f"STAGE B trained loss {histB[0]:.4f}→{histB[-1]:.4f} params={rep['params']:,} ({(time.time() - t0) / 60:.1f} min)")
        modeln, stn, _, _, _ = train_twin(Xt, YmB, YtB, 999, e_star, shuffle=True)
        TN = templates(modeln, Xt, stn)
        torch.save(dict(T={m: TB[m].cpu() for m in MICE}, TN={m: TN[m].cpu() for m in MICE}, hist=histB), ck)
    assert histB[-1] < histB[0], "stage B loss did not decrease"
    log(f"STAGE B + negctrl ready ({(time.time() - t0) / 60:.1f} min)")
    bank = {m: Bank([x[:, TRAIN_REPS] for x in Fo[m][:3]], H3, None) for m in MICE}
    cfg = {m: Cfg(harmon(Fo[m]), uw[m][3], 3, [0, 1, 2], [0, 1, 2], H2) for m in MICE}
    wO = {m: tens(np.repeat(uw[m][3].astype(np.float32), 10)) for m in MICE}
    q3 = {m: [tens(Fo[m][s][:, HELD_REP]) for s in range(3)] for m in MICE}
    L3 = lambda T, m: torch.stack([lda(q, T, bank[m].A) for q in q3[m]])
    L2 = lambda T, m: lda(cfg[m].Q.mean(1), T * wO[m], cfg[m].A)
    Z3 = {m: zrow(L3(TB[m], m)) for m in MICE}
    Z3n = {m: zrow(L3(TN[m], m)) for m in MICE}
    Z3k = {m: zrow(torch.stack([bank[m].lz(s, q) for s, q in enumerate(q3[m])])) for m in MICE}  # Base_KRR (LDA, KRR templates)
    Z3d = {m: zrow(torch.stack([lda(q, 0.5 * TB[m] + 0.5 * bank[m].P[s], bank[m].A) for s, q in enumerate(q3[m])])) for m in MICE}
    Z2 = {m: zrow(L2(TB[m], m)).cpu().numpy() for m in MICE}
    Z2n = {m: zrow(L2(TN[m], m)).cpu().numpy() for m in MICE}
    Z2k = {m: zrow(cfg[m].lz()).cpu().numpy() for m in MICE}
    Z2d = {m: zrow(lda(cfg[m].Q.mean(1), 0.5 * TB[m] * wO[m] + 0.5 * cfg[m].P, cfg[m].A)).cpu().numpy() for m in MICE}
    # row-permutation invariance gate (standalone twin scorer)
    perm = np.random.default_rng(0).permutation(G)
    a = lda(q3["mice1"][0][tens(perm)], TB["mice1"], bank["mice1"].A).cpu().numpy()
    b = lda(q3["mice1"][0], TB["mice1"], bank["mice1"].A).cpu().numpy()[perm]
    rep["row_perm_err"] = float(np.abs(a - b).max() / np.abs(b).max())
    assert np.allclose(a, b, atol=1e-4 * max(1.0, float(np.abs(b).max()))), rep["row_perm_err"]
    SHIP3 = {m: tens(np.load(MASTER / f"t3_f0_{m}.npz")["revised"]) for m in MICE}
    LB2 = {m: np.load(MASTER / f"t2_f0_{m}.npz")["L_base"] for m in MICE}
    rep["standalone_T3"] = {m: dict(**retrieval_stats(Z3[m].reshape(-1, G).cpu().numpy()),
                                    corr_DC_vs_shipped=corr_dc(Z3[m].reshape(-1, G).cpu().numpy(), np.log(np.maximum(SHIP3[m].reshape(-1, G).cpu().numpy(), 1e-30)))) for m in MICE}
    rep["standalone_T2"] = {m: dict(**retrieval_stats(Z2[m]), corr_DC_vs_shipped=corr_dc(Z2[m], LB2[m])) for m in MICE}
    rep["krr_lda_T3"] = {m: retrieval_stats(Z3k[m].reshape(-1, G).cpu().numpy()) for m in MICE}
    rep["krr_lda_T2"] = {m: retrieval_stats(Z2k[m]) for m in MICE}
    log(f"standalone T3 {rep['standalone_T3']} | KRR-LDA {rep['krr_lda_T3']}")
    log(f"standalone T2 {rep['standalone_T2']} | KRR-LDA {rep['krr_lda_T2']}")

    # ═════════ exact PNG — (A) pure standalone zero-KRR FIRST, then (B) 0%-KRR dual / nested fusion with α=0 anchor ═════════
    truth3 = np.tile(ids, 3)
    lr3 = {m: torch.log(SHIP3[m].clamp_min(1e-30)) for m in MICE}
    arms3 = {"twin_standalone_zeroKRR": lambda m: Z3[m] / tau_sa3, "negctrl_standalone": lambda m: Z3n[m] / tau_sa3,
             "base_krr_lda_standalone": lambda m: Z3k[m] / tau_sa3, "dual_twin_krr_standalone": lambda m: Z3d[m] / tau_sa3,
             "exp70_anchor_alpha0": lambda m: lr3[m], "exp70_temp_ctrl": lambda m: lr3[m] / T3c,
             "exp70_fused_twin": lambda m: (lr3[m] + g3s * Z3[m]) / T3s}
    arms2 = {"twin_standalone_zeroKRR": lambda m: (Z2[m], tau_sa2), "negctrl_standalone": lambda m: (Z2n[m], tau_sa2),
             "base_krr_lda_standalone": lambda m: (Z2k[m], tau_sa2), "dual_twin_krr_standalone": lambda m: (Z2d[m], tau_sa2),
             "T2_1_anchor_alpha0": lambda m: (LB2[m], 0.17), "T2_1_temp_ctrl": lambda m: (LB2[m], t2c),
             "T2_1_fused_twin": lambda m: (add_evidence(LB2[m], Z2[m], g2s).astype(np.float32), t2s)}
    sc3, sc2 = {}, {}
    for name, fn in arms2.items():
        sc2[name] = {}
        for m in MICE:
            L, tau = fn(m)
            sc2[name][m] = exact_png(ids[(posterior(L.astype(np.float32), tau) @ U2.T).argmax(1)], ids, pix, memo2)
        log(f"EXACT T2 {name:26s} m1={sc2[name]['mice1'].mean():.4f} m2={sc2[name]['mice2'].mean():.4f} mean={np.mean([sc2[name][x].mean() for x in MICE]):.4f}")
    for name, fn in arms3.items():
        sc3[name] = {m: exact_png(ids[decode(fn(m), Ut3).reshape(-1).cpu().numpy()], truth3, pix, memo3) for m in MICE}
        log(f"EXACT T3 {name:26s} m1={sc3[name]['mice1'].mean():.4f} m2={sc3[name]['mice2'].mean():.4f} mean={np.mean([sc3[name][x].mean() for x in MICE]):.4f}")
    arch = {m: np.load(RUNS / f"exp70_union_reranker/f0_{m}.npz")["score"].astype(np.float64) for m in MICE}
    cat = lambda d: np.concatenate([d[m] for m in MICE])
    summ = lambda sc, k: dict(m1=float(sc[k]["mice1"].mean()), m2=float(sc[k]["mice2"].mean()), mean=float(np.mean([sc[k][m].mean() for m in MICE])))
    vs = lambda a, b: dict(**zg(cat(a), cat(b)), d_m1=float(a["mice1"].mean() - b["mice1"].mean()), d_m2=float(a["mice2"].mean() - b["mice2"].mean()))
    rep["exact_T3"] = {k: summ(sc3, k) for k in arms3}
    rep["exact_T2"] = {k: summ(sc2, k) for k in arms2}
    rep["reference"] = dict(EXP112_standalone=dict(T3=19.96, T2=33.33), Base_KRR_Dual=dict(T3=20.30, T2=35.48),
                            exp70_archived=22.520, T2_1=38.982)
    rep["delta"] = dict(
        T3_fused_vs_archived=vs(sc3["exp70_fused_twin"], arch), T3_fused_vs_regen_anchor=vs(sc3["exp70_fused_twin"], sc3["exp70_anchor_alpha0"]),
        T3_fused_vs_temp_ctrl=vs(sc3["exp70_fused_twin"], sc3["exp70_temp_ctrl"]),
        T3_twin_vs_krr_lda=vs(sc3["twin_standalone_zeroKRR"], sc3["base_krr_lda_standalone"]),
        T2_fused_vs_T2_1=vs(sc2["T2_1_fused_twin"], sc2["T2_1_anchor_alpha0"]), T2_fused_vs_temp_ctrl=vs(sc2["T2_1_fused_twin"], sc2["T2_1_temp_ctrl"]),
        T2_twin_vs_krr_lda=vs(sc2["twin_standalone_zeroKRR"], sc2["base_krr_lda_standalone"]))
    sa3, sa2 = rep["exact_T3"]["twin_standalone_zeroKRR"]["mean"], rep["exact_T2"]["twin_standalone_zeroKRR"]["mean"]
    d3, d2 = rep["delta"]["T3_fused_vs_regen_anchor"], rep["delta"]["T2_fused_vs_T2_1"]
    c3, c2 = rep["delta"]["T3_fused_vs_temp_ctrl"], rep["delta"]["T2_fused_vs_temp_ctrl"]
    g = rep["gates"] = dict(
        negctrl_T3=rep["exact_T3"]["negctrl_standalone"]["mean"], negctrl_T2=rep["exact_T2"]["negctrl_standalone"]["mean"],
        negctrl_pass=bool(max(rep["exact_T3"]["negctrl_standalone"]["mean"], rep["exact_T2"]["negctrl_standalone"]["mean"]) <= 14.5),
        standalone_beats_EXP112_and_BaseKRRDual=bool(sa3 > 20.30 and sa2 > 35.48),
        lift_T3=bool(d3["delta"] >= 0.80 and d3["z"] >= 3.0 and c3["delta"] >= 0.80 and min(d3["d_m1"], d3["d_m2"]) >= -0.15
                     and rep["delta"]["T3_fused_vs_archived"]["delta"] >= 0.80),
        lift_T2=bool(d2["delta"] >= 0.80 and d2["z"] >= 3.0 and c2["delta"] >= 0.80 and min(d2["d_m1"], d2["d_m2"]) >= -0.15))
    rep["verdict"] = "PASS_TO_STAGE3" if (g["negctrl_pass"] and (g["standalone_beats_EXP112_and_BaseKRRDual"] or g["lift_T3"] or g["lift_T2"])) else "KILL"
    rep["wall_min"] = (time.time() - t0) / 60
    (OUT / "REPORT.json").write_text(json.dumps(clean(rep), indent=1))
    print(json.dumps(clean({k: rep[k] for k in ("inner_lock", "exact_T3", "exact_T2", "delta", "gates", "verdict", "wall_min")}), indent=1))
    assert g["negctrl_pass"], f"NEGATIVE CONTROL FAILED: {g}"


if __name__ == "__main__":
    main()
