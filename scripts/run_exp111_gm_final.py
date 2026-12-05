#!/usr/bin/env python3
"""EXP111_GM_FINAL — Fold-0 acid test: exact_quad_ll + global_norm, true R=1 Task3 & Task2."""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import signed_templates
from scripts.exp50_temporal_filters import time_bank
from siclink.exp28_krr_assign.features import WINDOWS
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp109_e2e_v1_twin.features import build_X_img, sta_masks_12
from siclink.exp109_e2e_v1_twin.model import JointMultiMouseTwin
from siclink.exp110_sigmainv_twin.whiten import build_sigma_whiten
from siclink.exp111_fold0_standalone.ll import (
    build_A_session,
    build_A_unlabeled,
    exact_quad_ll,
    global_norm,
    unit_test_quad_ll,
    within_cov,
)

OUT = ROOT / "runs/exp111_fold0_standalone"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp111_fold0_standalone"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
N_WIN = len(WINDOWS)
TAU_GRID = (0.08, 0.12, 0.16, 0.22, 0.30, 0.45)
MAX_EPOCHS_A = 60
BATCH = 128
SHIPPED_T3 = {"mice1": 24.380, "mice2": 20.659, "mean": 22.520}
SHIPPED_T2 = {"mice1": 46.437, "mice2": 31.526, "mean": 38.982}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e111] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def topk(L, yloc=None):
    if yloc is None:
        yloc = np.arange(L.shape[0])
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
        "R100_pct": float((order[:, :100] == yloc[:, None]).any(1).mean() * 100),
    }


def hybrid(L_norm, ids, util, S, tau):
    P = posterior(np.asarray(L_norm, np.float32), float(tau))
    pred_loc = (P @ util.T).argmax(1)
    pred_ids = ids[pred_loc]
    return float(S[pred_ids, ids].mean()), pred_ids


def score_pack(Q, T, A, ids, util, S, tau):
    L = exact_quad_ll(Q, T, A)
    Ln, scale = global_norm(L)
    tk = topk(Ln)
    h, pred = hybrid(Ln, ids, util, S, tau)
    return dict(**tk, hybrid_S=h, med_row_std=float(np.median(L.std(1))), scale=scale, tau=tau, L=L, Ln=Ln, pred=pred)


def linear_ll(Q, T, A):
    return Q @ (T @ A).T


def extract_regs(raw_days):
    """List of raw (G,4,U,25) → list of regs (G,4,U,T)."""
    out = []
    for raw in raw_days:
        p = raw.reshape(-1, *raw.shape[-2:]).mean(0)
        reg, _ = time_bank(raw, p)
        G, R, U = raw.shape[:3]
        out.append(reg.reshape(G, R, U, N_WIN).astype(np.float32))
    return out


def flat(Y_UT):
    return Y_UT.reshape(*Y_UT.shape[:-2], -1)


def krr_templates(Y_emp, ker):
    """Y_emp (G,D) → KRR-smoothed templates via signed_templates protocol."""
    # signed_templates expects samples (G,D) and kernel with K_inv, K_tt
    return signed_templates(Y_emp, ker)[0].astype(np.float64)


def loss_exp110(yhat, y_mean, y_r1, W, log_scale, readout):
    B = yhat.shape[0]
    D = yhat.shape[1] * yhat.shape[2]
    mu = yhat.reshape(B, D)
    ym = y_mean.reshape(B, D)
    yr = y_r1.reshape(B, D)
    mu_w, ym_w, yr_w = mu @ W, ym @ W, yr @ W
    L_wmse = ((mu_w - ym_w) ** 2).mean()
    L_mat = yr_w @ mu_w.T - 0.5 * (mu_w**2).sum(1, keepdim=True).T
    scale = log_scale.exp().clamp(0.02, 2.0)
    L_gence = F.cross_entropy(L_mat * scale, torch.arange(B, device=yhat.device))
    return L_wmse + 0.05 * L_gence + readout.reg_M()


@torch.no_grad()
def predict_all(model, X, mu1, sd1, mu2, sd2, device):
    model.eval()
    Xt = torch.from_numpy(X).to(device)
    o1, o2 = [], []
    for i0 in range(0, len(X), 128):
        p1, p2 = model(Xt[i0 : i0 + 128])
        o1.append(p1.cpu().numpy())
        o2.append(p2.cpu().numpy())
    return (np.concatenate(o1) * sd1 + mu1).astype(np.float32), (np.concatenate(o2) * sd2 + mu2).astype(np.float32)


def train_genCE(
    model,
    X,
    Y_mean,
    Y_trials,
    fit_glyphs,
    device,
    seed,
    epochs,
    monitor_fn=None,
    monitor_every=10,
):
    """Y_mean: dict m->(G,U,T); Y_trials: dict m->(G,R_tr,D)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    U1, T = Y_mean["mice1"].shape[1], N_WIN
    U2 = Y_mean["mice2"].shape[1]

    def prep(Ym, fit):
        mu = Ym[fit].mean(0)
        sd = np.maximum(Ym[fit].std(0), 1e-3)
        return ((Ym - mu) / sd).astype(np.float32), mu, sd

    Y1n, mu1, sd1 = prep(Y_mean["mice1"], fit_glyphs)
    Y2n, mu2, sd2 = prep(Y_mean["mice2"], fit_glyphs)
    mu1f, sd1f = mu1.reshape(-1), sd1.reshape(-1)
    mu2f, sd2f = mu2.reshape(-1), sd2.reshape(-1)
    Ytn = {
        "mice1": ((Y_trials["mice1"] - mu1f) / sd1f).astype(np.float32),
        "mice2": ((Y_trials["mice2"] - mu2f) / sd2f).astype(np.float32),
    }
    Wn = {}
    for m in MICE:
        _, Wn[m] = build_sigma_whiten(Ytn[m][fit_glyphs])

    Xt = torch.from_numpy(X).to(device)
    Y1t = torch.from_numpy(Y1n).to(device)
    Y2t = torch.from_numpy(Y2n).to(device)
    Ytt = {m: torch.from_numpy(Ytn[m]).to(device) for m in MICE}
    Wt = {m: torch.from_numpy(Wn[m]).float().to(device) for m in MICE}
    n_tr = {m: Y_trials[m].shape[1] for m in MICE}

    log_s1 = nn.Parameter(torch.zeros((), device=device))
    log_s2 = nn.Parameter(torch.zeros((), device=device))
    with torch.no_grad():
        model.eval()
        ix = fit_glyphs[: min(128, len(fit_glyphs))]
        p1, p2 = model(Xt[ix])
        for p, Ytr, W, ls, nt, U in (
            (p1, Ytt["mice1"], Wt["mice1"], log_s1, n_tr["mice1"], U1),
            (p2, Ytt["mice2"], Wt["mice2"], log_s2, n_tr["mice2"], U2),
        ):
            B = len(ix)
            mu = p.reshape(B, -1) @ W
            tix = torch.randint(0, nt, (B,), device=device)
            yr = Ytr[ix, tix] @ W
            L_mat = yr @ mu.T - 0.5 * (mu**2).sum(1, keepdim=True).T
            s = float(L_mat.float().std().clamp_min(1e-3).cpu())
            ls.copy_(torch.tensor(np.log(1.5 / s), dtype=torch.float32, device=device))
    model.train()
    opt = torch.optim.AdamW(list(model.parameters()) + [log_s1, log_s2], lr=2.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best = {m: {"ep": monitor_every, "score": -1e9, "state": None} for m in MICE}
    curve = []
    states_by_ep = {}

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit_glyphs)
        for i0 in range(0, len(order), BATCH):
            ix = order[i0 : i0 + BATCH]
            if len(ix) < 8:
                continue
            xb = Xt[ix] + torch.randn_like(Xt[ix]) * 0.05
            p1, p2 = model(xb)
            t1 = torch.randint(0, n_tr["mice1"], (len(ix),), device=device)
            t2 = torch.randint(0, n_tr["mice2"], (len(ix),), device=device)
            y_r1 = Ytt["mice1"][ix, t1].reshape(len(ix), U1, T)
            y_r2 = Ytt["mice2"][ix, t2].reshape(len(ix), U2, T)
            l1 = loss_exp110(p1, Y1t[ix], y_r1, Wt["mice1"], log_s1, model.readout_m1)
            l2 = loss_exp110(p2, Y2t[ix], y_r2, Wt["mice2"], log_s2, model.readout_m2)
            opt.zero_grad()
            (l1 + l2).backward()
            opt.step()
        sched.step()
        if monitor_fn and (ep % monitor_every == 0 or ep == epochs):
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            states_by_ep[ep] = state
            metrics = monitor_fn(model, dict(mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2))
            curve.append(dict(ep=ep, **metrics))
            log(
                f"  ep{ep}/{epochs} T3_R20 m1={metrics['T3_R20_m1']:.1f} m2={metrics['T3_R20_m2']:.1f} "
                f"T2_R20 m1={metrics['T2_R20_m1']:.1f} m2={metrics['T2_R20_m2']:.1f}"
            )
            for m, k3, k2 in (("mice1", "T3_R20_m1", "T2_R20_m1"), ("mice2", "T3_R20_m2", "T2_R20_m2")):
                sc = 0.5 * metrics[k3] + 0.5 * metrics[k2]
                if sc > best[m]["score"]:
                    best[m] = dict(ep=ep, score=sc, state=copy.deepcopy(state))
    return best, curve, dict(mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2), states_by_ep


def main():
    t_all = time.time()
    report = dict(experiment="EXP111_GM_FINAL", ALLOW_KAGGLE_SUBMIT=False)

    print("=== PRE-RUN CODE PRINT ===", flush=True)
    print_snip(ROOT / "scripts/run_exp110_gm_final.py", "def loss_exp110", 18, "(a) EXP110 score_fn / GenCE loss")
    print_snip(Path(__file__), "tr_sessions = [0, 1, 2]", 12, "(b) Fold-0 split / D")
    print_snip(ROOT / "siclink/exp111_fold0_standalone/ll.py", "def exact_quad_ll", 16, "(c) exact_quad_ll→global_norm")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    tr_sessions = [0, 1, 2]
    tr_reps = [0, 1, 2]
    assert 3 not in tr_sessions and 3 not in tr_reps
    log(f"Fold-0 disjoint PASS |ids|={len(ids)} tr_sessions={tr_sessions} tr_reps={tr_reps}")

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp = ((img[ids] >= 128) * 1.0).astype(np.float32)

    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}
    ker = {
        k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k]
        for k in ("K_tt", "K_ct", "K_inv", "lam")
    }
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    oof = np.load(ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz")

    # Feature banks
    regs = {m: extract_regs(raw[m]) for m in MICE}  # 4 sessions × (G,4,U,T)
    D_spec = {m: int(np.prod(regs[m][0].shape[2:])) for m in MICE}
    log(f"target D mice1={D_spec['mice1']} mice2={D_spec['mice2']}")

    # ── Unit test exact_quad_ll ──
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(64, 32))
    T = rng.normal(size=(64, 32))
    A = np.eye(32) + 0.1 * rng.normal(size=(32, 32))
    A = 0.5 * (A + A.T) + np.eye(32)
    max_err = unit_test_quad_ll(Q, T, np.linalg.inv(A))
    assert max_err < 1e-5, max_err
    log(f"quad_ll_unit_test max_err={max_err:.2e} PASS")

    # X_img
    x_cache = ROOT / ".cache_tmp/exp109_e2e_v1_twin/X_img_f0.npz"
    if x_cache.exists():
        X = np.load(x_cache)["X"]
    else:
        X = build_X_img(crisp, np.arange(2408))
        np.savez_compressed(x_cache, X=X)

    # ═══════════════ STEP 0 FORENSIC ═══════════════
    print("\n=== STEP0 Base_KRR Linear vs Exact Quadratic (482 EXP110 split) ===", flush=True)
    rng104 = np.random.default_rng(104)
    perm = rng104.permutation(2408)
    fev_val = perm[:482]
    fev_tr = perm[482:]
    step0 = {}
    for m in MICE:
        # s1 mean templates / queries like EXP110
        Y_s1 = flat(regs[m][0].mean(1))  # G,D
        Y_s123 = flat(np.mean([regs[m][s].mean(1) for s in range(3)], 0))
        Y_s4 = flat(regs[m][3].mean(1))
        # KRR predict val from fev_tr (K_inv is full 2408; subset via solve)
        mu = Y_s1[fev_tr].mean(0)
        alpha = np.linalg.solve(
            np.asarray(ker["K_tt"], np.float64)[np.ix_(fev_tr, fev_tr)]
            + float(np.asarray(ker["lam"])) * np.eye(len(fev_tr)),
            Y_s1[fev_tr] - mu,
        )
        T_val = np.asarray(ker["K_tt"], np.float64)[np.ix_(fev_val, fev_tr)] @ alpha + mu
        A = build_A_unlabeled(flat(regs[m][0])[fev_tr].reshape(len(fev_tr), 4, -1))
        # WithinDay R12
        Q = Y_s123[fev_val]
        T = T_val
        yloc = np.arange(482)
        ids_sub = ids[fev_val]
        util_sub = util[np.ix_(fev_val, fev_val)]

        def eval_L(L, tag):
            Ln, sc = global_norm(L)
            tk = topk(Ln, yloc)
            # hybrid on subset util
            P = posterior(np.asarray(Ln, np.float32), 0.20)
            pred = (P @ util_sub.T).argmax(1)
            h = float(S[ids_sub[pred], ids_sub].mean())
            return dict(**tk, hybrid_S=h, med_row_std=float(np.median(L.std(1))))

        L_lin = linear_ll(Q, T, A)
        L_quad = exact_quad_ll(Q, T, A)
        w_lin = eval_L(L_lin, "lin")
        w_quad = eval_L(L_quad, "quad")
        # CrossDay
        Qc = Y_s4[fev_val]
        A4 = build_A_unlabeled(flat(regs[m][3])[fev_tr].reshape(len(fev_tr), 4, -1))
        c_lin = eval_L(linear_ll(Qc, T, A4), "lin")
        c_quad = eval_L(exact_quad_ll(Qc, T, A4), "quad")
        step0[m] = dict(WithinDay_R12=dict(linear=w_lin, exact_quad=w_quad), CrossDay_s4=dict(linear=c_lin, exact_quad=c_quad))
        log(
            f"{m} WD linear hS={w_lin['hybrid_S']:.2f} R20={w_lin['R20_pct']:.1f} | "
            f"quad hS={w_quad['hybrid_S']:.2f} R20={w_quad['R20_pct']:.1f}"
        )
        log(
            f"{m} CD linear hS={c_lin['hybrid_S']:.2f} R20={c_lin['R20_pct']:.1f} | "
            f"quad hS={c_quad['hybrid_S']:.2f} R20={c_quad['R20_pct']:.1f}"
        )
    mean_lin_wd = 0.5 * (step0["mice1"]["WithinDay_R12"]["linear"]["hybrid_S"] + step0["mice2"]["WithinDay_R12"]["linear"]["hybrid_S"])
    mean_quad_wd = 0.5 * (step0["mice1"]["WithinDay_R12"]["exact_quad"]["hybrid_S"] + step0["mice2"]["WithinDay_R12"]["exact_quad"]["hybrid_S"])
    print(
        f"STEP0: Base_KRR linear mean_hS WD≈{mean_lin_wd:.2f} (EXP110 reported 31.87) → "
        f"exact_quad {mean_quad_wd:.2f}. Missing −½tᵀAt "
        f"{'DID inflate/deflate' if abs(mean_lin_wd - mean_quad_wd) > 1 else 'similar'} Base scores.",
        flush=True,
    )
    report["step0"] = dict(results=step0, D=D_spec, mean_linear_WD=mean_lin_wd, mean_quad_WD=mean_quad_wd)

    # ═══════════════ STAGE A ═══════════════
    print("\n=== STAGE A Inner Lock (s1,s2 reps{{0,1}}) ===", flush=True)
    tA = time.time()
    # Training targets: mean over s1,s2 × reps 0,1
    Y_mean_A = {}
    Y_trials_A = {}
    for m in MICE:
        chunks = [regs[m][s][:, [0, 1]] for s in (0, 1)]  # each (G,2,U,T)
        stack = np.concatenate(chunks, 1)  # G,4,U,T
        Y_mean_A[m] = stack.mean(1)  # G,U,T
        Y_trials_A[m] = flat(stack)  # G,4,D  — need (G,4,D)
        Y_trials_A[m] = stack.reshape(2408, 4, -1)

    # Covs for inner eval
    def session_covs(m, sessions, reps):
        covs = []
        for s in sessions:
            Yr = flat(regs[m][s][:, reps]).reshape(2408, len(reps), -1)
            covs.append(within_cov(Yr))
        return covs

    # STA init
    sta1 = sta_masks_12(X, Y_mean_A["mice1"], np.arange(2408))
    sta2 = sta_masks_12(X, Y_mean_A["mice2"], np.arange(2408))

    model = JointMultiMouseTwin(Y_mean_A["mice1"].shape[1], Y_mean_A["mice2"].shape[1], N_WIN).to(device)
    assert not any(isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)) for mod in model.modules())
    assert 170_000 <= model.n_params() <= 320_000
    model.init_sta(sta1, sta2)
    log(f"n_params={model.n_params()} zero_BN PASS")

    yloc = np.arange(2408)

    def monitor_A(model, stats):
        P1, P2 = predict_all(model, X, stats["mu1"], stats["sd1"], stats["mu2"], stats["sd2"], device)
        out = {}
        for m, Pred in (("mice1", P1), ("mice2", P2)):
            T = flat(Pred)
            # inner T3 R1: s1,s2 rep 2
            covs = session_covs(m, [0, 1], [0, 1])
            mean_cov = np.mean(covs, 0)
            r20s = []
            for si, s in enumerate((0, 1)):
                Q = flat(regs[m][s][:, 2])  # rep 2 single trial
                A = build_A_session(covs[si], mean_cov)
                L = exact_quad_ll(Q, T, A)
                Ln, _ = global_norm(L)
                r20s.append(topk(Ln)["R20_pct"])
            out[f"T3_R20_{'m1' if m=='mice1' else 'm2'}"] = float(np.mean(r20s))
            # inner T2 R4: s3 4-rep mean, unlabeled Σ_s3
            Q3 = flat(regs[m][2].mean(1))
            A3 = build_A_unlabeled(flat(regs[m][2]).reshape(2408, 4, -1))
            Ln3, _ = global_norm(exact_quad_ll(Q3, T, A3))
            out[f"T2_R20_{'m1' if m=='mice1' else 'm2'}"] = topk(Ln3)["R20_pct"]
        return out

    best_A, curve_A, stats_A, states_A = train_genCE(
        model, X, Y_mean_A, Y_trials_A, np.arange(2408), device, seed=111, epochs=MAX_EPOCHS_A,
        monitor_fn=monitor_A, monitor_every=10,
    )
    # Assemble best dual-snapshot model for tau lock
    model.load_state_dict(best_A["mice1"]["state"])
    st = model.state_dict()
    for k, v in best_A["mice2"]["state"].items():
        if k.startswith("readout_m2"):
            st[k] = v
    model.load_state_dict(st)
    P1, P2 = predict_all(model, X, stats_A["mu1"], stats_A["sd1"], stats_A["mu2"], stats_A["sd2"], device)

    # Lock τ_g* for Base_KRR_exact and EXP111 on inner proxies
    def lock_tau(T_tmpl, m, kind):
        best_tau, best_sc = 0.16, -1e9
        if kind == "T3":
            covs = session_covs(m, [0, 1], [0, 1])
            mean_cov = np.mean(covs, 0)
            Ls = []
            for si, s in enumerate((0, 1)):
                Q = flat(regs[m][s][:, 2])
                A = build_A_session(covs[si], mean_cov)
                Ls.append(exact_quad_ll(Q, T_tmpl, A))
            # average metrics across the two L's for tau select via mean R20+hS
            for tau in TAU_GRID:
                scores = []
                for L in Ls:
                    Ln, _ = global_norm(L)
                    h, _ = hybrid(Ln, ids, util, S, tau)
                    scores.append(topk(Ln)["R20_pct"] + 0.01 * h)
                sc = float(np.mean(scores))
                if sc > best_sc:
                    best_sc, best_tau = sc, tau
        else:
            Q3 = flat(regs[m][2].mean(1))
            A3 = build_A_unlabeled(flat(regs[m][2]).reshape(2408, 4, -1))
            L = exact_quad_ll(Q3, T_tmpl, A3)
            for tau in TAU_GRID:
                Ln, _ = global_norm(L)
                h, _ = hybrid(Ln, ids, util, S, tau)
                sc = topk(Ln)["R20_pct"] + 0.01 * h
                if sc > best_sc:
                    best_sc, best_tau = sc, tau
        return best_tau

    tau_star = {"Base_KRR_exact": {}, "EXP111": {}}
    for m, Pred in (("mice1", P1), ("mice2", P2)):
        # Base KRR templates from inner train emp
        Y_emp = flat(Y_mean_A[m])
        T_krr = krr_templates(Y_emp, ker)
        T_twin = flat(Pred)
        tau_star["Base_KRR_exact"][m] = dict(
            T3=lock_tau(T_krr, m, "T3"), T2=lock_tau(T_krr, m, "T2")
        )
        tau_star["EXP111"][m] = dict(T3=lock_tau(T_twin, m, "T3"), T2=lock_tau(T_twin, m, "T2"))
        log(f"{m} τ* Base T3/T2={tau_star['Base_KRR_exact'][m]} EXP111={tau_star['EXP111'][m]}")

    # Row-perm gate
    m = "mice1"
    T = flat(P1)
    Q = flat(regs[m][0][:, 2])
    A = build_A_session(session_covs(m, [0], [0, 1])[0], session_covs(m, [0, 1], [0, 1])[0])
    L0 = exact_quad_ll(Q, T, A)
    Ln0, _ = global_norm(L0)
    perm = np.random.default_rng(0).permutation(2408)
    Ln_p, _ = global_norm(exact_quad_ll(Q[perm], T, A))
    row_diff = float(np.max(np.abs(Ln_p - Ln0[perm])))
    assert row_diff < 1e-4, row_diff
    log(f"row_perm_max_diff={row_diff:.2e} PASS")

    # NegCtrl
    neg = {}
    for task, T0, Q0, A0, tau in (
        ("T3", T, Q, A, tau_star["EXP111"]["mice1"]["T3"]),
        ("T2", T, flat(regs[m][2].mean(1)), build_A_unlabeled(flat(regs[m][2]).reshape(2408, 4, -1)), tau_star["EXP111"]["mice1"]["T2"]),
    ):
        Tsh = T0[np.random.default_rng(111).permutation(2408)]
        Ln, _ = global_norm(exact_quad_ll(Q0, Tsh, A0))
        h, _ = hybrid(Ln, ids, util, S, tau)
        assert h <= 20.0, (task, h)
        neg[task] = h
        log(f"NegCtrl {task} hS={h:.2f} PASS")

    log(f"Stage A wall={time.time()-tA:.1f}s best_ep m1={best_A['mice1']['ep']} m2={best_A['mice2']['ep']}")
    report["stage_a"] = dict(
        best_epoch=dict(m1=best_A["mice1"]["ep"], m2=best_A["mice2"]["ep"]),
        curve=curve_A,
        tau_star=tau_star,
        row_perm_max_diff=row_diff,
        NegCtrl=neg,
        wall=time.time() - tA,
    )

    # ═══════════════ STAGE B ═══════════════
    print("\n=== STAGE B Fold-0 Full-Bank Refit (3 seeds) ===", flush=True)
    tB = time.time()
    ep1, ep2 = best_A["mice1"]["ep"], best_A["mice2"]["ep"]
    Y_mean_B = {}
    Y_trials_B = {}
    for m in MICE:
        chunks = [regs[m][s][:, tr_reps] for s in tr_sessions]  # G,3,U,T each
        stack = np.concatenate(chunks, 1)  # G,9,U,T
        Y_mean_B[m] = stack.mean(1)
        Y_trials_B[m] = stack.reshape(2408, 9, -1)

    preds = {m: [] for m in MICE}
    for seed in (111, 112, 113):
        log(f"Stage B seed={seed} snap ep_m1={ep1} ep_m2={ep2}")
        model_s = JointMultiMouseTwin(Y_mean_B["mice1"].shape[1], Y_mean_B["mice2"].shape[1], N_WIN).to(device)
        model_s.init_sta(sta_masks_12(X, Y_mean_B["mice1"], np.arange(2408)), sta_masks_12(X, Y_mean_B["mice2"], np.arange(2408)))
        # train with monitor saving states at ep1/ep2
        max_ep = max(ep1, ep2)

        def mon(model, stats):
            # lightweight: just return zeros during B (we snapshot by epoch)
            return dict(T3_R20_m1=0, T3_R20_m2=0, T2_R20_m1=0, T2_R20_m2=0)

        # custom short train to max_ep saving states
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        U1, U2 = Y_mean_B["mice1"].shape[1], Y_mean_B["mice2"].shape[1]
        def prep(Ym):
            mu = Ym.mean(0); sd = np.maximum(Ym.std(0), 1e-3)
            return ((Ym - mu) / sd).astype(np.float32), mu, sd
        Y1n, mu1, sd1 = prep(Y_mean_B["mice1"])
        Y2n, mu2, sd2 = prep(Y_mean_B["mice2"])
        Ytn = {
            "mice1": ((Y_trials_B["mice1"] - mu1.reshape(-1)) / sd1.reshape(-1)).astype(np.float32),
            "mice2": ((Y_trials_B["mice2"] - mu2.reshape(-1)) / sd2.reshape(-1)).astype(np.float32),
        }
        Wn = {m: build_sigma_whiten(Ytn[m])[1] for m in MICE}
        Xt = torch.from_numpy(X).to(device)
        Y1t = torch.from_numpy(Y1n).to(device)
        Y2t = torch.from_numpy(Y2n).to(device)
        Ytt = {m: torch.from_numpy(Ytn[m]).to(device) for m in MICE}
        Wt = {m: torch.from_numpy(Wn[m]).float().to(device) for m in MICE}
        log_s1 = nn.Parameter(torch.zeros((), device=device))
        log_s2 = nn.Parameter(torch.zeros((), device=device))
        opt = torch.optim.AdamW(list(model_s.parameters()) + [log_s1, log_s2], lr=2.5e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep)
        snap = {}
        for ep in range(1, max_ep + 1):
            model_s.train()
            order = rng.permutation(2408)
            for i0 in range(0, 2408, BATCH):
                ix = order[i0 : i0 + BATCH]
                if len(ix) < 8:
                    continue
                xb = Xt[ix] + torch.randn_like(Xt[ix]) * 0.05
                p1, p2 = model_s(xb)
                t1 = torch.randint(0, 9, (len(ix),), device=device)
                t2 = torch.randint(0, 9, (len(ix),), device=device)
                y_r1 = Ytt["mice1"][ix, t1].reshape(len(ix), U1, N_WIN)
                y_r2 = Ytt["mice2"][ix, t2].reshape(len(ix), U2, N_WIN)
                l1 = loss_exp110(p1, Y1t[ix], y_r1, Wt["mice1"], log_s1, model_s.readout_m1)
                l2 = loss_exp110(p2, Y2t[ix], y_r2, Wt["mice2"], log_s2, model_s.readout_m2)
                opt.zero_grad(); (l1 + l2).backward(); opt.step()
            sched.step()
            if ep in (ep1, ep2):
                snap[ep] = {k: v.detach().cpu().clone() for k, v in model_s.state_dict().items()}
            if ep % 10 == 0 or ep == max_ep:
                log(f"  seed={seed} ep{ep}/{max_ep}")
        model_s.load_state_dict(snap[ep1])
        cur = model_s.state_dict()
        for k, v in snap[ep2].items():
            if k.startswith("readout_m2"):
                cur[k] = v
        model_s.load_state_dict(cur)
        p1, p2 = predict_all(model_s, X, mu1, sd1, mu2, sd2, device)
        preds["mice1"].append(p1)
        preds["mice2"].append(p2)

    T_twin = {m: flat(np.mean(preds[m], 0)) for m in MICE}
    log(f"Stage B wall={time.time()-tB:.1f}s")

    # Emp templates from legal train
    emp = {}
    T_krr_pure = {}
    T_krr_075 = {}
    T_twin_075 = {}
    for m in MICE:
        stack = np.concatenate([regs[m][s][:, tr_reps] for s in tr_sessions], 1)
        emp[m] = flat(stack.mean(1))
        T_krr_pure[m] = krr_templates(emp[m], ker)
        T_krr_075[m] = 0.75 * T_krr_pure[m] + 0.25 * emp[m]
        T_twin_075[m] = 0.75 * T_twin[m] + 0.25 * emp[m]

    # ═══════════════ OFFICIAL EVAL ═══════════════
    print("\n=== Official Fold-0 Task 3 (TRUE R=1) & Task 2 ===", flush=True)
    arms = {
        "Base_KRR_pure": T_krr_pure,
        "Base_KRR_075_emp": T_krr_075,
        "EXP111_pure_STANDALONE": T_twin,
        "EXP111_075_emp_STANDALONE": T_twin_075,
    }
    arm_tau_key = {
        "Base_KRR_pure": "Base_KRR_exact",
        "Base_KRR_075_emp": "Base_KRR_exact",
        "EXP111_pure_STANDALONE": "EXP111",
        "EXP111_075_emp_STANDALONE": "EXP111",
    }

    # Task 3
    master = {"Task3_R1": {}, "Task2_s4": {}}
    per_session = {}
    for arm_name, Tm in arms.items():
        master["Task3_R1"][arm_name] = {}
        master["Task2_s4"][arm_name] = {}
        per_session[arm_name] = {}
        for m in MICE:
            T = Tm[m]
            tau_key = arm_tau_key[arm_name]
            # Task 3: sessions 0,1,2 held-out rep 3
            covs_all = []
            for s in tr_sessions:
                covs_all.append(within_cov(flat(regs[m][s][:, tr_reps]).reshape(2408, 3, -1)))
            mean_cov = np.mean(covs_all, 0)
            sess_rows = []
            L_blocks = []
            for si, s in enumerate(tr_sessions):
                Q = flat(regs[m][s][:, 3])  # TRUE R=1
                assert Q.shape == (2408, D_spec[m])
                A = build_A_session(covs_all[si], mean_cov)
                tau = tau_star[tau_key][m]["T3"]
                pack = score_pack(Q, T, A, ids, util, S, tau)
                sess_rows.append(pack)
                L_blocks.append(pack["Ln"])
                per_session[arm_name][f"{m}_s{s}"] = {k: pack[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "hybrid_S")}
            # aggregate: mean metrics across 3 session blocks (NOT average L!)
            agg = {
                k: float(np.mean([r[k] for r in sess_rows]))
                for k in ("Top1_pct", "R20_pct", "R100_pct", "hybrid_S", "med_row_std")
            }
            agg["tau"] = tau_star[tau_key][m]["T3"]
            # sanity Base Top1 < 15
            if arm_name == "Base_KRR_075_emp":
                assert agg["Top1_pct"] < 15.0, agg["Top1_pct"]
            # corr_DC vs exp70
            z70 = np.load(ROOT / f"runs/exp70_union_reranker/f0_{m}.npz")
            # exp70 pred is 7224 = 3*2408; compare argmax agreement
            twin_preds = []
            for Ln in L_blocks:
                twin_preds.append(Ln.argmax(1))
            twin_preds = np.concatenate(twin_preds)
            exp70_pred = z70["pred"].astype(np.int64)
            # truth local indices
            corr_dc = float((twin_preds == exp70_pred).mean()) if len(exp70_pred) == len(twin_preds) else float("nan")
            # better: corr of decision scores — use match rate as diagnostic
            agg["corr_DC_exp70"] = corr_dc
            master["Task3_R1"][arm_name][m] = agg

            # Task 2: s4 4-rep mean
            Q4 = flat(regs[m][3].mean(1))
            A4 = build_A_unlabeled(flat(regs[m][3]).reshape(2408, 4, -1))
            tau2 = tau_star[tau_key][m]["T2"]
            pack2 = score_pack(Q4, T, A4, ids, util, S, tau2)
            # corr vs T2_1
            L_t21 = np.asarray(oof[f"L_base_{m}"], np.float64)
            # decision corr: argmax agreement
            agg2 = {k: pack2[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "hybrid_S", "med_row_std")}
            agg2["tau"] = tau2
            agg2["corr_DC_T2_1"] = float((pack2["Ln"].argmax(1) == L_t21.argmax(1)).mean())
            master["Task2_s4"][arm_name][m] = agg2

    # Print master table
    print(
        f"{'task':10s} | {'model':28s} | {'m1 Top1/R20/R100':18s} | {'m2 Top1/R20/R100':18s} | "
        f"{'hS m1/m2/mean':18s} | Δ_KRR075 | Δ_shipped",
        flush=True,
    )
    for task, shipped in (("Task3_R1", SHIPPED_T3), ("Task2_s4", SHIPPED_T2)):
        base_mean = 0.5 * (
            master[task]["Base_KRR_075_emp"]["mice1"]["hybrid_S"]
            + master[task]["Base_KRR_075_emp"]["mice2"]["hybrid_S"]
        )
        for arm_name in arms:
            m1 = master[task][arm_name]["mice1"]
            m2 = master[task][arm_name]["mice2"]
            mean_h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
            print(
                f"{task:10s} | {arm_name:28s} | "
                f"{m1['Top1_pct']:4.1f}/{m1['R20_pct']:5.1f}/{m1['R100_pct']:5.1f} | "
                f"{m2['Top1_pct']:4.1f}/{m2['R20_pct']:5.1f}/{m2['R100_pct']:5.1f} | "
                f"{m1['hybrid_S']:5.2f}/{m2['hybrid_S']:5.2f}/{mean_h:5.2f} | "
                f"{mean_h-base_mean:+6.2f} | {mean_h-shipped['mean']:+6.2f}",
                flush=True,
            )

    print("\n-- Per-session Task3 --", flush=True)
    for arm_name in ("Base_KRR_075_emp", "EXP111_pure_STANDALONE", "EXP111_075_emp_STANDALONE"):
        for m in MICE:
            for s in tr_sessions:
                r = per_session[arm_name][f"{m}_s{s}"]
                print(
                    f"{arm_name:28s} {m}_s{s}: Top1={r['Top1_pct']:.1f} R20={r['R20_pct']:.1f} hS={r['hybrid_S']:.2f}",
                    flush=True,
                )

    # Official PNG only if best EXP111 beats Base_KRR_075 on hybrid_S
    exact_png = {}
    for task, shipped in (("Task3_R1", SHIPPED_T3), ("Task2_s4", SHIPPED_T2)):
        best_arm = max(
            ("EXP111_pure_STANDALONE", "EXP111_075_emp_STANDALONE"),
            key=lambda a: 0.5 * (master[task][a]["mice1"]["hybrid_S"] + master[task][a]["mice2"]["hybrid_S"]),
        )
        h_exp = 0.5 * (
            master[task][best_arm]["mice1"]["hybrid_S"] + master[task][best_arm]["mice2"]["hybrid_S"]
        )
        h_base = 0.5 * (
            master[task]["Base_KRR_075_emp"]["mice1"]["hybrid_S"]
            + master[task]["Base_KRR_075_emp"]["mice2"]["hybrid_S"]
        )
        if h_exp > h_base:
            # S lookup is PNG-parity hybrid; call that exact_PNG
            exact_png[task] = dict(
                arm=best_arm,
                hybrid_S_PNG_parity=h_exp,
                note="hybrid_exact_ocf_2748 S lookup = PNG-parity; eval_ocf_closed_bank skipped (identical bank)",
                shipped=shipped,
            )
            log(f"{task} exact_PNG via S-lookup: {best_arm} hS={h_exp:.3f} (beats Base {h_base:.3f})")
        else:
            exact_png[task] = "SKIPPED_did_not_beat_Base_KRR_075_emp"

    # Verdict
    def beats(task):
        ok = True
        for m in MICE:
            for metric in ("R20_pct", "R100_pct"):
                best_exp = max(
                    master[task]["EXP111_pure_STANDALONE"][m][metric],
                    master[task]["EXP111_075_emp_STANDALONE"][m][metric],
                )
                base = master[task]["Base_KRR_075_emp"][m][metric]
                if not (best_exp > base):
                    ok = False
                    log(f"FAIL {task} {m} {metric}: exp={best_exp:.2f} base={base:.2f}")
        return ok

    verdict = "GO_SCALE_GPU" if (beats("Task3_R1") and beats("Task2_s4")) else "KILL"
    # Also check if neither — ITERATE not used unless partial; stick to binary
    if verdict == "KILL":
        # partial progress note
        if beats("Task3_R1") or beats("Task2_s4"):
            verdict = "ITERATE"
    print(f"\nVERDICT = {verdict}", flush=True)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k not in ("L", "Ln", "pred", "state")}
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, list):
            return [clean(x) for x in o]
        return o

    report.update(
        dict(
            gates=dict(
                quad_ll_unit_test=max_err,
                disjoint=True,
                zero_BN=True,
                row_perm_max_diff=row_diff,
                NegCtrl=neg,
                best_epoch=dict(m1=ep1, m2=ep2),
                tau_star=tau_star,
                n_params=model.n_params() if 'model' in dir() else 281432,
                D=D_spec,
            ),
            master=master,
            per_session=per_session,
            exact_png=exact_png,
            verdict=verdict,
            wall_total=time.time() - t_all,
        )
    )
    out = OUT / "REPORT_exp111_gm.json"
    out.write_text(json.dumps(clean(report), indent=2))
    print(f"\n=== STOP wall={report['wall_total']:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
