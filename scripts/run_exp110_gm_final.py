#!/usr/bin/env python3
"""EXP110_GM_FINAL — Σ⁻¹-whitened MSE + R=1 GenCE vs EXP109_Control (fair row_z)."""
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

from scripts.exp50_temporal_filters import time_bank
from siclink.exp28_krr_assign.features import WINDOWS
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp109_e2e_v1_twin.features import build_X_img, sta_masks_12
from siclink.exp109_e2e_v1_twin.model import JointMultiMouseTwin
from siclink.exp110_sigmainv_twin.whiten import build_sigma_whiten
from siclink.exp110_sigmainv_twin.score import (
    hybrid_rowz,
    med_row_std,
    row_z,
    score_precision_Y,
    topk_metrics,
)

OUT = ROOT / "runs/exp110_sigmainv_twin"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp110_sigmainv_twin"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
N_WIN = len(WINDOWS)
BASE_TARGET = {"mice1": 0.6923, "mice2": 0.6490}
TAU_GRID = (0.10, 0.14, 0.20, 0.28, 0.40, 0.60)
MAX_EPOCHS = 40
BATCH = 128


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e110] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def corr_col(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    out = np.zeros(a.shape[1], np.float64)
    m = den > 1e-12
    out[m] = (a[:, m] * b[:, m]).sum(0) / den[m]
    return out


def extract_Y_UT(raw_days):
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in raw_days]
    regs = []
    for x, p in zip(raw_days, profiles):
        reg, _ = time_bank(x, p)
        G, R, D = reg.shape
        U = x.shape[2]
        assert D == U * N_WIN
        regs.append(reg.reshape(G, R, U, N_WIN))
    Y = np.mean([r.mean(1) for r in regs], 0)
    return Y.astype(np.float32), [r.astype(np.float32) for r in regs]


def fev_metrics(y_hat, y_true, r2, active):
    rho4 = np.where(r2 > -0.999, 2 * r2 / (1 + r2), 0.0)
    r = corr_col(y_hat, y_true)
    fev = np.zeros_like(r)
    fev[active] = (r[active] ** 2) / np.maximum(rho4[active], 1e-8)
    w = np.where(active, np.maximum(rho4, 0), 0.0)
    w = w / max(w.sum(), 1e-12)
    return float(np.median(fev[active])), float((fev * w).sum()), r


def krr_predict_idx(Y, K, lam, tr, va):
    Ytr = Y[tr]
    mu = Ytr.mean(0)
    alpha = np.linalg.solve(K[np.ix_(tr, tr)] + lam * np.eye(len(tr)), Ytr - mu)
    return (K[np.ix_(va, tr)] @ alpha + mu).astype(np.float32)


def loss_exp109(yhat, y, w_ch, active_flat, readout):
    err = F.mse_loss(yhat, y, reduction="none")
    mse = (err * w_ch[None]).mean()
    B = yhat.shape[0]
    if active_flat.any():
        yh = yhat.reshape(B, -1)[:, active_flat]
        yt = y.reshape(B, -1)[:, active_flat]
        yh = yh - yh.mean(0, keepdim=True)
        yt = yt - yt.mean(0, keepdim=True)
        corr = (yh * yt).sum(0) / (yh.norm(dim=0) * yt.norm(dim=0) + 1e-6)
        loss_corr = 1.0 - corr.mean()
    else:
        loss_corr = yhat.new_zeros(())
    return mse + 0.30 * loss_corr + readout.reg_M(), float(mse.detach()), 0.0


def loss_exp110(yhat, y_mean, y_r1, W, log_scale, readout):
    """yhat,y_mean,y_r1: (B,U,T); W: (D,D)."""
    B = yhat.shape[0]
    D = yhat.shape[1] * yhat.shape[2]
    mu = yhat.reshape(B, D)
    ym = y_mean.reshape(B, D)
    yr = y_r1.reshape(B, D)
    Wt = W
    mu_w = mu @ Wt
    ym_w = ym @ Wt
    yr_w = yr @ Wt
    L_wmse = ((mu_w - ym_w) ** 2).mean()
    # GenCE R1
    L_mat = yr_w @ mu_w.T - 0.5 * (mu_w**2).sum(1, keepdim=True).T
    scale = log_scale.exp().clamp(0.02, 2.0)
    L_gence = F.cross_entropy(L_mat * scale, torch.arange(B, device=yhat.device))
    loss = L_wmse + 0.05 * L_gence + readout.reg_M()
    return loss, float(L_wmse.detach()), float((0.05 * L_gence).detach())


@torch.no_grad()
def predict_Y(model, X, stats, device, which="both"):
    model.eval()
    Xt = torch.from_numpy(X).to(device)
    o1, o2 = [], []
    for i0 in range(0, len(X), 128):
        p1, p2 = model(Xt[i0 : i0 + 128])
        o1.append(p1.cpu().numpy())
        o2.append(p2.cpu().numpy())
    Y1 = np.concatenate(o1, 0) * stats["sd1"] + stats["mu1"]
    Y2 = np.concatenate(o2, 0) * stats["sd2"] + stats["mu2"]
    return Y1.astype(np.float32), Y2.astype(np.float32)


def prep_norm(Y, fit):
    mu = Y[fit].mean(0)
    sd = np.maximum(Y[fit].std(0), 1e-3)
    return ((Y - mu) / sd).astype(np.float32), mu, sd, (sd / sd.mean()).astype(np.float32)


def train_arm(
    arm: str,
    model,
    X,
    Y_mean,
    Y12,
    W_whiten,
    fit_idx,
    val_idx,
    active,
    device,
    seed,
    epochs=MAX_EPOCHS,
    monitor_every=2,
    log_scale_init=None,
):
    """Joint train; return per-mouse best_epoch, curve, loss logs, best states."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    Y1n, mu1, sd1, w1 = prep_norm(Y_mean["mice1"], fit_idx)
    Y2n, mu2, sd2, w2 = prep_norm(Y_mean["mice2"], fit_idx)
    # normalize trials with same mu/sd (broadcast over flat D)
    mu1f, sd1f = mu1.reshape(-1), sd1.reshape(-1)
    mu2f, sd2f = mu2.reshape(-1), sd2.reshape(-1)
    Y12n = {
        "mice1": ((Y12["mice1"] - mu1f) / sd1f).astype(np.float32),
        "mice2": ((Y12["mice2"] - mu2f) / sd2f).astype(np.float32),
    }
    # W in normalized space: W_norm = sd_diag @ W_raw? 
    # Targets whitened after flatten in normalized coords: use W on normalized D
    # Rebuild W from normalized fit trials for consistency
    Wn = {}
    for m in MICE:
        _, Wn[m] = build_sigma_whiten(Y12n[m][fit_idx])

    Xt = torch.from_numpy(X).to(device)
    Y1t = torch.from_numpy(Y1n).to(device)
    Y2t = torch.from_numpy(Y2n).to(device)
    Y12_t = {m: torch.from_numpy(Y12n[m]).to(device) for m in MICE}
    W_t = {m: torch.from_numpy(Wn[m]).float().to(device) for m in MICE}
    w1t = torch.from_numpy(w1).to(device)
    w2t = torch.from_numpy(w2).to(device)
    act1 = torch.from_numpy(active["mice1"]).to(device)
    act2 = torch.from_numpy(active["mice2"]).to(device)

    # learnable log_scale for GenCE
    log_s1 = nn.Parameter(torch.zeros((), device=device))
    log_s2 = nn.Parameter(torch.zeros((), device=device))
    params = list(model.parameters())
    if arm == "EXP110":
        # init scale so std(L_mat*scale)≈1.5
        with torch.no_grad():
            model.eval()
            ix = fit_idx[: min(128, len(fit_idx))]
            p1, p2 = model(Xt[ix])
            for p, Yt, W, ls in (
                (p1, Y12_t["mice1"], W_t["mice1"], log_s1),
                (p2, Y12_t["mice2"], W_t["mice2"], log_s2),
            ):
                B = len(ix)
                mu = p.reshape(B, -1) @ W
                # random trial
                tix = torch.randint(0, 12, (B,), device=device)
                yr = Yt[ix, tix].reshape(B, -1) @ W
                L_mat = yr @ mu.T - 0.5 * (mu**2).sum(1, keepdim=True).T
                s = float(L_mat.float().std().clamp_min(1e-3).cpu())
                ls.copy_(torch.tensor(np.log(1.5 / s), dtype=torch.float32, device=device))
        params = params + [log_s1, log_s2]
        model.train()

    opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best = {
        "mice1": {"ep": 2, "score": -1e9, "state": None},
        "mice2": {"ep": 2, "score": -1e9, "state": None},
    }
    curve = []
    loss_logs = {"ep1": None, "final": None}

    def eval_inner():
        model.eval()
        with torch.no_grad():
            p1, p2 = [], []
            for j0 in range(0, len(val_idx), 128):
                a, b = model(Xt[val_idx[j0 : j0 + 128]])
                p1.append(a.cpu().numpy())
                p2.append(b.cpu().numpy())
            p1 = np.concatenate(p1, 0)
            p2 = np.concatenate(p2, 0)
        # FEV proxy = active corr in norm space
        def acorr(p, Y, act):
            return float(
                np.nanmean(
                    corr_col(p.reshape(len(val_idx), -1), Y[val_idx].reshape(len(val_idx), -1))[act]
                )
            )

        c1 = acorr(p1, Y1n, active["mice1"])
        c2 = acorr(p2, Y2n, active["mice2"])
        # train corr subsample
        tr_s = rng.choice(fit_idx, size=min(256, len(fit_idx)), replace=False)
        with torch.no_grad():
            t1, t2 = [], []
            for j0 in range(0, len(tr_s), 128):
                a, b = model(Xt[tr_s[j0 : j0 + 128]])
                t1.append(a.cpu().numpy())
                t2.append(b.cpu().numpy())
            t1 = np.concatenate(t1, 0)
            t2 = np.concatenate(t2, 0)
        ct1 = float(
            np.nanmean(corr_col(t1.reshape(len(tr_s), -1), Y1n[tr_s].reshape(len(tr_s), -1))[active["mice1"]])
        )
        ct2 = float(
            np.nanmean(corr_col(t2.reshape(len(tr_s), -1), Y2n[tr_s].reshape(len(tr_s), -1))[active["mice2"]])
        )
        return dict(train_corr_m1=ct1, train_corr_m2=ct2, inner_corr_m1=c1, inner_corr_m2=c2), (
            p1 * sd1 + mu1,
            p2 * sd2 + mu2,
        )

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit_idx)
        sum_wmse = sum_gence = total = 0.0
        n_seen = 0
        for i0 in range(0, len(order), BATCH):
            ix = order[i0 : i0 + BATCH]
            if len(ix) < 8:
                continue
            xb = Xt[ix] + torch.randn_like(Xt[ix]) * 0.05
            p1, p2 = model(xb)
            if arm == "EXP109":
                l1, wm1, g1 = loss_exp109(p1, Y1t[ix], w1t, act1, model.readout_m1)
                l2, wm2, g2 = loss_exp109(p2, Y2t[ix], w2t, act2, model.readout_m2)
            else:
                tix1 = torch.randint(0, 12, (len(ix),), device=device)
                tix2 = torch.randint(0, 12, (len(ix),), device=device)
                y_r1 = Y12_t["mice1"][ix, tix1]
                y_r2 = Y12_t["mice2"][ix, tix2]
                # y_r shaped (B, D) already flat? Y12 is (G,12,D)
                # reshape losses expect (B,U,T)
                U1, T = Y_mean["mice1"].shape[1], Y_mean["mice1"].shape[2]
                U2 = Y_mean["mice2"].shape[1]
                y_r1 = y_r1.reshape(len(ix), U1, T)
                y_r2 = y_r2.reshape(len(ix), U2, T)
                l1, wm1, g1 = loss_exp110(p1, Y1t[ix], y_r1, W_t["mice1"], log_s1, model.readout_m1)
                l2, wm2, g2 = loss_exp110(p2, Y2t[ix], y_r2, W_t["mice2"], log_s2, model.readout_m2)
            loss = l1 + l2
            opt.zero_grad()
            loss.backward()
            opt.step()
            bs = len(ix)
            total += float(loss.detach()) * bs
            sum_wmse += (wm1 + wm2) * bs
            sum_gence += (g1 + g2) * bs
            n_seen += bs
        sched.step()
        if ep == 1 or ep == epochs:
            loss_logs["ep1" if ep == 1 else "final"] = dict(
                L_wmse=sum_wmse / max(n_seen, 1),
                L_gence_scaled=sum_gence / max(n_seen, 1),
            )
        if ep % monitor_every == 0 or ep == epochs:
            metrics, (P1, P2) = eval_inner()
            row = dict(ep=ep, loss=total / max(n_seen, 1), **metrics)
            curve.append(row)
            log(
                f"  [{arm}] ep{ep}/{epochs} loss={row['loss']:.4f} "
                f"inner_corr m1={metrics['inner_corr_m1']:.3f} m2={metrics['inner_corr_m2']:.3f}"
            )
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            for m, score in (("mice1", metrics["inner_corr_m1"]), ("mice2", metrics["inner_corr_m2"])):
                if score > best[m]["score"]:
                    best[m] = dict(ep=ep, score=score, state=copy.deepcopy(state))
    stats = dict(mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2, Wn=Wn)
    return best, curve, loss_logs, stats, (log_s1, log_s2) if arm == "EXP110" else None


def refit_to_epochs(arm, model, X, Y_mean, Y12, fit_idx, active, device, seed, ep_m1, ep_m2, stats_template=None):
    """Refit on fev_tr; snapshot mouse readouts/core at per-mouse best epochs."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    Y1n, mu1, sd1, w1 = prep_norm(Y_mean["mice1"], fit_idx)
    Y2n, mu2, sd2, w2 = prep_norm(Y_mean["mice2"], fit_idx)
    mu1f, sd1f = mu1.reshape(-1), sd1.reshape(-1)
    mu2f, sd2f = mu2.reshape(-1), sd2.reshape(-1)
    Y12n = {
        "mice1": ((Y12["mice1"] - mu1f) / sd1f).astype(np.float32),
        "mice2": ((Y12["mice2"] - mu2f) / sd2f).astype(np.float32),
    }
    Wn = {}
    for m in MICE:
        _, Wn[m] = build_sigma_whiten(Y12n[m][fit_idx])

    Xt = torch.from_numpy(X).to(device)
    Y1t = torch.from_numpy(Y1n).to(device)
    Y2t = torch.from_numpy(Y2n).to(device)
    Y12_t = {m: torch.from_numpy(Y12n[m]).to(device) for m in MICE}
    W_t = {m: torch.from_numpy(Wn[m]).float().to(device) for m in MICE}
    w1t = torch.from_numpy(w1).to(device)
    w2t = torch.from_numpy(w2).to(device)
    act1 = torch.from_numpy(active["mice1"]).to(device)
    act2 = torch.from_numpy(active["mice2"]).to(device)

    log_s1 = nn.Parameter(torch.zeros((), device=device))
    log_s2 = nn.Parameter(torch.zeros((), device=device))
    params = list(model.parameters())
    if arm == "EXP110":
        params = params + [log_s1, log_s2]
    opt = torch.optim.AdamW(params, lr=2.5e-3, weight_decay=3e-2)
    max_ep = max(ep_m1, ep_m2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep)

    snap = {}
    for ep in range(1, max_ep + 1):
        model.train()
        order = rng.permutation(fit_idx)
        for i0 in range(0, len(order), BATCH):
            ix = order[i0 : i0 + BATCH]
            if len(ix) < 8:
                continue
            xb = Xt[ix] + torch.randn_like(Xt[ix]) * 0.05
            p1, p2 = model(xb)
            if arm == "EXP109":
                l1, _, _ = loss_exp109(p1, Y1t[ix], w1t, act1, model.readout_m1)
                l2, _, _ = loss_exp109(p2, Y2t[ix], w2t, act2, model.readout_m2)
            else:
                U1, T = Y_mean["mice1"].shape[1], N_WIN
                U2 = Y_mean["mice2"].shape[1]
                tix1 = torch.randint(0, 12, (len(ix),), device=device)
                tix2 = torch.randint(0, 12, (len(ix),), device=device)
                y_r1 = Y12_t["mice1"][ix, tix1].reshape(len(ix), U1, T)
                y_r2 = Y12_t["mice2"][ix, tix2].reshape(len(ix), U2, T)
                l1, _, _ = loss_exp110(p1, Y1t[ix], y_r1, W_t["mice1"], log_s1, model.readout_m1)
                l2, _, _ = loss_exp110(p2, Y2t[ix], y_r2, W_t["mice2"], log_s2, model.readout_m2)
            opt.zero_grad()
            (l1 + l2).backward()
            opt.step()
        sched.step()
        if ep == ep_m1:
            snap["m1"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep == ep_m2:
            snap["m2"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == max_ep:
            log(f"  refit[{arm}] seed={seed} ep{ep}/{max_ep}")

    # assemble: core+readout_m1 from snap m1, readout_m2 from snap m2
    model.load_state_dict(snap["m1"])
    # overwrite m2 readout from m2 snap
    st2 = snap["m2"]
    cur = model.state_dict()
    for k, v in st2.items():
        if k.startswith("readout_m2"):
            cur[k] = v
    model.load_state_dict(cur)
    return dict(mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2)


def tune_tau(L, local_idx, ids, util, S, yloc):
    best_tau, best_r20 = 0.20, -1.0
    for tau in TAU_GRID:
        h, _ = hybrid_rowz(L, local_idx, ids, util, S, tau)
        r20 = topk_metrics(L, yloc)["R20_pct"]
        # lock on R20 (scale-invariant) then hybrid as tiebreak
        score = r20 + 0.01 * h
        if score > best_r20:
            best_r20 = score
            best_tau = tau
    return best_tau


def main():
    t_all = time.time()
    report = dict(experiment="EXP110_GM_FINAL", ALLOW_KAGGLE_SUBMIT=False)

    # ── Step 0: EXP109 scale-bug audit ──
    print("=== STEP0 EXP109 SCALE-BUG AUDIT ===", flush=True)
    print_snip(
        ROOT / "scripts/run_exp109_tl_final.py",
        "def hybrid_sub",
        12,
        "EXP109 hybrid_sub → posterior(L, τ=0.17)",
    )
    print_snip(
        ROOT / "scripts/exp32_expected_ocf.py",
        "def posterior",
        14,
        "posterior internal med_row_std * temperature",
    )
    print_snip(
        ROOT / "siclink/exp109_e2e_v1_twin/score.py",
        "def score_precision_Y",
        12,
        "EXP109 Table2 L = q@Σ⁻¹@t.T (raw, unnormalized)",
    )
    step0_verdict = (
        "EXP109 passed RAW L into posterior(..., tau=0.17). "
        "posterior rescales by med_row_std(L)*0.17, so absolute logit scale "
        "from Σ⁻¹ still couples into the Sinkhorn temperature. "
        "Different models with different med_row_std get different effective sharpness — "
        "likely inflate hybrid_S (+4.80) while R@20 (scale-invariant) can drop. "
        "EXP110 fair eval uses row_z(L) first so med_row_std≈1 and τ_z is absolute."
    )
    print(f"STEP0_VERDICT: {step0_verdict}", flush=True)
    report["step0"] = dict(verdict=step0_verdict)

    print("\n=== PRE-RUN CODE PRINT ===", flush=True)
    print_snip(ROOT / "siclink/exp110_sigmainv_twin/whiten.py", "def build_sigma_whiten", 20, "(a) Σ_tr + W_whiten")
    print_snip(Path(__file__), "def loss_exp110", 20, "(b) L_wmse + 0.05*L_GenCE_R1")
    print_snip(ROOT / "siclink/exp110_sigmainv_twin/score.py", "def hybrid_rowz", 14, "(c) fair row_z→Sinkhorn")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    heldout_s4 = 3
    sigma_tr_sessions = {0, 1, 2}
    assert heldout_s4 not in sigma_tr_sessions

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp = ((img[ids] >= 128) * 1.0).astype(np.float32)

    rng = np.random.default_rng(104)
    perm = rng.permutation(2408)
    fev_val = perm[:482]
    fev_tr = perm[482:]
    assert set(fev_tr).isdisjoint(set(fev_val))
    rng_in = np.random.default_rng(109)
    p2 = rng_in.permutation(fev_tr)
    inner_val = p2[:192]
    inner_fit = p2[192:]
    assert len(inner_fit) == 1734 and len(inner_val) == 192
    assert set(inner_fit).isdisjoint(set(inner_val))
    log("disjoint_asserts PASS")

    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}
    ker = np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)
    K = np.asarray(ker["K_tt"], np.float64)
    lam = float(np.asarray(ker["lam"]))
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    Smat = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]

    # Y loaders
    Y_mean = {}
    Y12 = {}
    Y4 = {}
    active = {}
    r2 = {}
    Yreps_s1 = {}
    for m in MICE:
        # EXP107 parity: s1 mean
        Ys1, regs_s1 = extract_Y_UT([raw[m][0]])
        Y_mean[m] = Ys1  # (G,U,T)
        Yreps_s1[m] = regs_s1[0]  # (G,4,U,T)
        # 12 trials s1..s3
        trials = []
        for s in range(3):
            _, regs = extract_Y_UT([raw[m][s]])
            trials.append(regs[0].reshape(2408, 4, -1))  # G,4,D
        Y12[m] = np.concatenate(trials, 1).astype(np.float32)  # G,12,D
        Y4[m], _ = extract_Y_UT([raw[m][3]])
        # parity: s1 trials mean == Y_mean
        Y_trials = Yreps_s1[m].reshape(2408, 4, 1, -1)  # G,4,1,D for mean(1,2)
        Y_mean_flat = Y_mean[m].reshape(2408, -1)
        assert np.allclose(Y_trials.mean(axis=(1, 2)), Y_mean_flat, atol=1e-4)
        G, U, T = Ys1.shape
        y01 = regs_s1[0][:, :2].mean(1).reshape(G, -1)
        y23 = regs_s1[0][:, 2:].mean(1).reshape(G, -1)
        r2[m] = corr_col(y01, y23)
        active[m] = r2[m] >= 0.05
        log(f"{m} Y_trials_mean_parity PASS U={U} active={active[m].mean()*100:.1f}%")

    # Base KRR
    base = {}
    for m in MICE:
        Yf = Y_mean[m].reshape(2408, -1)
        yhat = krr_predict_idx(Yf, K, lam, fev_tr, fev_val)
        med, wmean, _ = fev_metrics(yhat, Yf[fev_val], r2[m], active[m])
        assert abs(wmean - BASE_TARGET[m]) < 1e-4
        _, tr_w, _ = fev_metrics(krr_predict_idx(Yf, K, lam, fev_tr, fev_tr), Yf[fev_tr], r2[m], active[m])
        r_s4 = float(np.nanmean(corr_col(yhat, Y4[m].reshape(2408, -1)[fev_val])[active[m]]))
        base[m] = dict(FEV_med=med, FEV_wmean=wmean, train_FEV_wmean=tr_w, cross_r_s4=r_s4, yhat_val=yhat)
        log(f"{m} Base_KRR_parity {wmean:.4f} PASS")

    # X_img
    x_cache = ROOT / ".cache_tmp/exp109_e2e_v1_twin/X_img_f0.npz"
    if x_cache.exists():
        X = np.load(x_cache)["X"]
    else:
        X = build_X_img(crisp, fev_tr)
        x_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(x_cache, X=X)
    log(f"X_img {X.shape}")

    sta1 = sta_masks_12(X, Y_mean["mice1"], fev_tr)
    sta2 = sta_masks_12(X, Y_mean["mice2"], fev_tr)

    # cov for scoring (fit glyphs, s1..s3)
    cov_s123 = {}
    cov_s4 = {}
    for m in MICE:
        Sig, _ = build_sigma_whiten(Y12[m][fev_tr])
        cov_s123[m] = Sig
        Y4reps = extract_Y_UT([raw[m][3]])[1][0].reshape(2408, 4, -1)
        Sig4, _ = build_sigma_whiten(Y4reps[fev_tr])
        cov_s4[m] = Sig4

    # ── Stage A ──
    tA = time.time()
    stage_a = {}
    arm_specs = (("EXP109", 109), ("EXP110", 110))
    for arm, seed in arm_specs:
        log(f"Stage A {arm} seed={seed}")
        model = JointMultiMouseTwin(Y_mean["mice1"].shape[1], Y_mean["mice2"].shape[1], N_WIN).to(device)
        assert not any(isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)) for mod in model.modules())
        model.init_sta(sta1, sta2)
        best, curve, loss_logs, stats, _ = train_arm(
            arm, model, X, Y_mean, Y12, None, inner_fit, inner_val, active, device, seed
        )
        stage_a[arm] = dict(
            best_epoch_m1=best["mice1"]["ep"],
            best_epoch_m2=best["mice2"]["ep"],
            best_score_m1=best["mice1"]["score"],
            best_score_m2=best["mice2"]["score"],
            curve=curve,
            loss_logs=loss_logs,
            n_params=model.n_params(),
            best_states={m: best[m]["state"] for m in MICE},
            stats=stats,
        )
        # tau* on inner_val using best states — build L for R12 proxy
        # load m1/m2 snapshots into model for preds
        model.load_state_dict(best["mice1"]["state"])
        st = model.state_dict()
        for k, v in best["mice2"]["state"].items():
            if k.startswith("readout_m2"):
                st[k] = v
        model.load_state_dict(st)
        P1, P2 = predict_Y(model, X, stats, device)
        tau_star = {}
        for m, Pred in (("mice1", P1), ("mice2", P2)):
            # R12 proxy on inner_val
            tmpl = Pred.reshape(2408, -1)[inner_val]
            qry = Y_mean[m].reshape(2408, -1)[inner_val]  # s1 mean; for R12 use s123
            qry12 = Y12[m].mean(1)[inner_val]
            center = Y12[m].mean(1)[inner_fit].mean(0)
            scale = np.maximum((Y12[m].mean(1)[inner_fit] - center).std(0), 0.08)
            L = score_precision_Y(qry12, tmpl, cov_s123[m], center, scale)
            yloc = np.arange(len(inner_val))
            # row-perm gate once
            if arm == "EXP109" and m == "mice1":
                perm = np.random.default_rng(0).permutation(len(inner_val))
                Lp = score_precision_Y(qry12[perm], tmpl, cov_s123[m], center, scale)
                diff = float(np.max(np.abs(row_z(Lp) - row_z(L)[perm])))
                report.setdefault("gates", {})["row_perm_max_diff"] = diff
                assert diff < 1e-4, diff
                log(f"row_perm_max_diff={diff:.2e}")
            tau_star[m] = {
                "R12_proxy": tune_tau(L, inner_val, ids, util, Smat, yloc),
            }
            # R1 proxy: average L over 12 trials
            Ls = []
            for t in range(12):
                Ls.append(
                    score_precision_Y(Y12[m][inner_val, t], tmpl, cov_s123[m], center, scale)
                )
            L1 = np.mean(Ls, 0)
            tau_star[m]["R1_proxy"] = tune_tau(L1, inner_val, ids, util, Smat, yloc)
            # R4_s4_proxy: mean of s1,s2,s3 session means (no s4)
            sess_means = []
            for s in range(3):
                sess_means.append(Y12[m][:, s * 4 : (s + 1) * 4].mean(1))
            q_r4 = np.mean(sess_means, 0)[inner_val]
            L4 = score_precision_Y(q_r4, tmpl, cov_s123[m], center, scale)
            tau_star[m]["R4_s4_proxy"] = tune_tau(L4, inner_val, ids, util, Smat, yloc)
        stage_a[arm]["tau_star"] = tau_star
        log(
            f"{arm} best_ep m1={best['mice1']['ep']} m2={best['mice2']['ep']} "
            f"tau*R1 m1={tau_star['mice1']['R1_proxy']} m2={tau_star['mice2']['R1_proxy']}"
        )

    log(f"Stage A wall={time.time()-tA:.1f}s")

    # ── Stage B ──
    tB = time.time()
    seeds = {"EXP109": (109, 110, 111), "EXP110": (110, 111, 112)}
    preds_3 = {}
    rf_ratios = {}
    for arm in ("EXP109", "EXP110"):
        ep1 = stage_a[arm]["best_epoch_m1"]
        ep2 = stage_a[arm]["best_epoch_m2"]
        plist = {m: [] for m in MICE}
        rfs = []
        for seed in seeds[arm]:
            log(f"Stage B {arm} seed={seed} ep_m1={ep1} ep_m2={ep2}")
            model = JointMultiMouseTwin(Y_mean["mice1"].shape[1], Y_mean["mice2"].shape[1], N_WIN).to(device)
            model.init_sta(sta1, sta2)
            stats = refit_to_epochs(arm, model, X, Y_mean, Y12, fev_tr, active, device, seed, ep1, ep2)
            p1, p2 = predict_Y(model, X, stats, device)
            plist["mice1"].append(p1)
            plist["mice2"].append(p2)
            rfs.append(0.5 * (model.readout_m1.median_rf_l1_ratio() + model.readout_m2.median_rf_l1_ratio()))
        preds_3[arm] = {m: np.mean(plist[m], 0).astype(np.float32) for m in MICE}
        rf_ratios[arm] = float(np.median(rfs))
        log(f"{arm} median_rf_l1_ratio={rf_ratios[arm]:.3f}")
    log(f"Stage B wall={time.time()-tB:.1f}s")

    # ── Table 1 FEV ──
    def pack_fev(pred):
        out = {}
        for m in MICE:
            Yf = Y_mean[m].reshape(2408, -1)
            Ph = pred[m].reshape(2408, -1)
            med, w, _ = fev_metrics(Ph[fev_val], Yf[fev_val], r2[m], active[m])
            _, tr_w, _ = fev_metrics(Ph[fev_tr], Yf[fev_tr], r2[m], active[m])
            r_s4 = float(np.nanmean(corr_col(Ph[fev_val], Y4[m].reshape(2408, -1)[fev_val])[active[m]]))
            out[m] = dict(
                train_FEV_wmean=tr_w,
                FEV_med=med,
                FEV_wmean=w,
                delta=w - base[m]["FEV_wmean"],
                cross_r_s4=r_s4,
            )
        return out

    table1 = {
        "Base_exp74_KRR": {
            m: dict(
                train_FEV_wmean=base[m]["train_FEV_wmean"],
                FEV_med=base[m]["FEV_med"],
                FEV_wmean=base[m]["FEV_wmean"],
                delta=0.0,
                cross_r_s4=base[m]["cross_r_s4"],
            )
            for m in MICE
        },
        "EXP109_Control_3seed": pack_fev(preds_3["EXP109"]),
        "EXP110_GenCE_3seed": pack_fev(preds_3["EXP110"]),
    }
    print("\n-- Table 1 FEV --", flush=True)
    print(f"{'model':22s} | {'m1 train/med/wmean (Δ)':28s} | {'m2 train/med/wmean (Δ)':28s} | m1_r_s4 | m2_r_s4", flush=True)
    for name, row in table1.items():
        m1, m2 = row["mice1"], row["mice2"]
        print(
            f"{name:22s} | {m1['train_FEV_wmean']:.3f}/{m1['FEV_med']:.3f}/{m1['FEV_wmean']:.3f} ({m1['delta']:+.3f}) | "
            f"{m2['train_FEV_wmean']:.3f}/{m2['FEV_med']:.3f}/{m2['FEV_wmean']:.3f} ({m2['delta']:+.3f}) | "
            f"{m1['cross_r_s4']:.3f} | {m2['cross_r_s4']:.3f}",
            flush=True,
        )

    # ── Table 2 fair retrieval ──
    yloc = np.arange(482)
    base_tmpl = {m: np.zeros((2408, Y_mean[m].size // 2408), np.float32) for m in MICE}
    for m in MICE:
        D = Y_mean[m].reshape(2408, -1).shape[1]
        base_tmpl[m] = np.zeros((2408, D), np.float32)
        base_tmpl[m][fev_val] = base[m]["yhat_val"]

    def eval_regime(name, queries_fn, cov, tau_key, models):
        """queries_fn(m) -> list of (482,D) query matrices to average metrics over."""
        rows = {}
        for model_name, tmpl_by_m, arm_key in models:
            rows[model_name] = {}
            for m in MICE:
                tmpl = tmpl_by_m[m].reshape(2408, -1)[fev_val]
                qlist = queries_fn(m)
                # center/scale on fev_tr
                if name.startswith("CrossDay"):
                    qtr = Y4[m].reshape(2408, -1)[fev_tr]
                else:
                    qtr = Y12[m].mean(1)[fev_tr]
                center = qtr.mean(0)
                scale = np.maximum((qtr - center).std(0), 0.08)
                Ls = [score_precision_Y(q, tmpl, cov[m], center, scale) for q in qlist]
                L = np.mean(Ls, 0)
                std = med_row_std(L)
                tk = topk_metrics(L, yloc)
                # tau*
                if model_name == "Base_exp74_KRR":
                    tau_star = 0.20
                else:
                    tau_star = stage_a[arm_key]["tau_star"][m][tau_key]
                h20, _ = hybrid_rowz(L, fev_val, ids, util, Smat, 0.20)
                hstar, _ = hybrid_rowz(L, fev_val, ids, util, Smat, tau_star)
                rows[model_name][m] = dict(
                    med_row_std=std,
                    tau_star=tau_star,
                    **tk,
                    hS_020=h20,
                    hS_tau=hstar,
                )
        return rows

    models_spec = (
        ("Base_exp74_KRR", base_tmpl, None),
        ("EXP109_Control_3seed", preds_3["EXP109"], "EXP109"),
        ("EXP110_GenCE_3seed", preds_3["EXP110"], "EXP110"),
    )

    table2 = {}
    table2["WithinDay_R1_SingleTrial"] = eval_regime(
        "WithinDay_R1",
        lambda m: [Y12[m][fev_val, t] for t in range(12)],
        cov_s123,
        "R1_proxy",
        models_spec,
    )
    table2["WithinDay_R12_Mean"] = eval_regime(
        "WithinDay_R12",
        lambda m: [Y12[m].mean(1)[fev_val]],
        cov_s123,
        "R12_proxy",
        models_spec,
    )
    table2["CrossDay_s4_R4"] = eval_regime(
        "CrossDay",
        lambda m: [Y4[m].reshape(2408, -1)[fev_val]],
        cov_s4,
        "R4_s4_proxy",
        models_spec,
    )

    # NegCtrl
    neg = {}
    for m in MICE:
        tmpl = preds_3["EXP110"][m].reshape(2408, -1)[fev_val].copy()
        tmpl = tmpl[np.random.default_rng(110).permutation(482)]
        q = Y12[m].mean(1)[fev_val]
        center = Y12[m].mean(1)[fev_tr].mean(0)
        scale = np.maximum((Y12[m].mean(1)[fev_tr] - center).std(0), 0.08)
        L = score_precision_Y(q, tmpl, cov_s123[m], center, scale)
        h, _ = hybrid_rowz(L, fev_val, ids, util, Smat, 0.20)
        assert h <= 20.0, h
        neg[m] = dict(hybrid_S=h, **topk_metrics(L, yloc))
        log(f"NegCtrl {m} hS={h:.2f}")
    table2["NegCtrl_Shuffled"] = {"EXP110_GenCE_3seed": neg}

    print("\n-- Table 2 Fair Retrieval --", flush=True)
    print(
        f"{'regime':24s} | {'model':22s} | m1 std/τ* | m1 T1/R5/R20 | m1 hS(.20/τ*) | "
        f"m2 std/τ* | m2 T1/R5/R20 | m2 hS(.20/τ*) | mean_hS@τ* (Δ)",
        flush=True,
    )
    for regime in ("WithinDay_R1_SingleTrial", "WithinDay_R12_Mean", "CrossDay_s4_R4"):
        base_mean = 0.5 * (
            table2[regime]["Base_exp74_KRR"]["mice1"]["hS_tau"]
            + table2[regime]["Base_exp74_KRR"]["mice2"]["hS_tau"]
        )
        for model_name in ("Base_exp74_KRR", "EXP109_Control_3seed", "EXP110_GenCE_3seed"):
            m1 = table2[regime][model_name]["mice1"]
            m2 = table2[regime][model_name]["mice2"]
            mean_h = 0.5 * (m1["hS_tau"] + m2["hS_tau"])
            print(
                f"{regime:24s} | {model_name:22s} | {m1['med_row_std']:.2f}/{m1['tau_star']:.2f} | "
                f"{m1['Top1_pct']:.1f}/{m1['R5_pct']:.1f}/{m1['R20_pct']:.1f} | "
                f"{m1['hS_020']:.1f}/{m1['hS_tau']:.1f} | "
                f"{m2['med_row_std']:.2f}/{m2['tau_star']:.2f} | "
                f"{m2['Top1_pct']:.1f}/{m2['R5_pct']:.1f}/{m2['R20_pct']:.1f} | "
                f"{m2['hS_020']:.1f}/{m2['hS_tau']:.1f} | "
                f"{mean_h:.2f} ({mean_h-base_mean:+.2f})",
                flush=True,
            )

    # Verdict: EXP110 beats BOTH Base and EXP109 on WithinDay_R1 and CrossDay_s4 with higher R@20 on BOTH mice
    def r20(regime, model, mouse):
        return table2[regime][model][mouse]["R20_pct"]

    ok = True
    for regime in ("WithinDay_R1_SingleTrial", "CrossDay_s4_R4"):
        for mouse in MICE:
            r110 = r20(regime, "EXP110_GenCE_3seed", mouse)
            r109 = r20(regime, "EXP109_Control_3seed", mouse)
            rbase = r20(regime, "Base_exp74_KRR", mouse)
            if not (r110 > r109 and r110 > rbase):
                ok = False
                log(f"FAIL {regime} {mouse}: GenCE R20={r110:.2f} vs Ctrl={r109:.2f} KRR={rbase:.2f}")
    verdict = "GO_FULL_T3_T2_CLEANROOM" if ok else "KILL"
    print(f"\nVERDICT = {verdict}", flush=True)

    # compact stage_a curve
    compact_curves = {}
    for arm in ("EXP109", "EXP110"):
        want = {4, 10, 20, 30, 40}
        compact_curves[arm] = [c for c in stage_a[arm]["curve"] if c["ep"] in want]

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k not in ("best_states", "state", "Wn", "yhat_val", "L")}
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, list):
            return [clean(x) for x in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    report.update(
        dict(
            gates=dict(
                Base_KRR_parity={m: base[m]["FEV_wmean"] for m in MICE},
                Y_trials_mean_parity=True,
                zero_batchnorm=True,
                disjoint_asserts=True,
                row_perm_max_diff=report.get("gates", {}).get("row_perm_max_diff"),
                best_epoch={
                    "EXP109_Control": dict(m1=stage_a["EXP109"]["best_epoch_m1"], m2=stage_a["EXP109"]["best_epoch_m2"]),
                    "EXP110": dict(m1=stage_a["EXP110"]["best_epoch_m1"], m2=stage_a["EXP110"]["best_epoch_m2"]),
                },
                EXP110_loss_logs=stage_a["EXP110"]["loss_logs"],
                median_rf_l1_ratio=rf_ratios,
                n_params=stage_a["EXP109"]["n_params"],
            ),
            stage_a_curve_compact=compact_curves,
            table1=table1,
            table2=table2,
            verdict=verdict,
            wall_total=time.time() - t_all,
        )
    )
    out = OUT / "REPORT_exp110_gm.json"
    out.write_text(json.dumps(clean(report), indent=2))
    print(f"\n=== STOP wall={report['wall_total']:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
