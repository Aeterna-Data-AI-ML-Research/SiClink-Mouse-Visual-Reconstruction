#!/usr/bin/env python3
"""EXP109_TL_FINAL — joint multi-mouse 2D-CNN + free spatial-mask V1 twin vs Base_exp74_KRR."""
from __future__ import annotations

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
from scripts.exp50_temporal_filters import time_bank
from siclink.exp28_krr_assign.features import WINDOWS
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp109_e2e_v1_twin.features import build_X_img, sta_masks_12
from siclink.exp109_e2e_v1_twin.model import JointMultiMouseTwin
from siclink.exp109_e2e_v1_twin.score import fit_cov_from_Y, score_precision_Y

OUT = ROOT / "runs/exp109_e2e_v1_twin"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp109_e2e_v1_twin"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
N_WIN = len(WINDOWS)
assert N_WIN == 6
BASE_TARGET = {"mice1": 0.6923, "mice2": 0.6490}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e109] {msg}", flush=True)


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
        assert D == U * N_WIN, (D, U, N_WIN)
        regs.append(reg.reshape(G, R, U, N_WIN))
    Y = np.mean([r.mean(1) for r in regs], 0)
    return Y.astype(np.float32), regs[0].astype(np.float32)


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


def hybrid_sub(L, local_idx, ids_all, util, S, tau=0.17):
    """L/util indexed in fold-local 0..2407 order; local_idx selects the 482-subset."""
    P = posterior(np.asarray(L, np.float32), float(tau))
    u = util[np.ix_(local_idx, local_idx)]
    pred_sub = (P @ u.T).argmax(1)
    pred_ids = ids_all[local_idx[pred_sub]]
    true_ids = ids_all[local_idx]
    return float(S[pred_ids, true_ids].mean()), pred_sub


def topk_local(L, yloc):
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
    }


def mouse_loss(yhat, y, w_ch, active_flat, readout):
    # yhat,y: B,U,T ; w_ch: U,T
    err = F.mse_loss(yhat, y, reduction="none")
    mse = (err * w_ch[None]).mean()
    # batch corr on active flat channels
    B = yhat.shape[0]
    yh = yhat.reshape(B, -1)
    yt = y.reshape(B, -1)
    if active_flat.any():
        yh = yh[:, active_flat]
        yt = yt[:, active_flat]
        yh = yh - yh.mean(0, keepdim=True)
        yt = yt - yt.mean(0, keepdim=True)
        corr = (yh * yt).sum(0) / (yh.norm(dim=0) * yt.norm(dim=0) + 1e-6)
        loss_corr = 1.0 - corr.mean()
    else:
        loss_corr = yh.new_zeros(())
    return mse + 0.30 * loss_corr + readout.reg_M()


def train_joint(
    model,
    X,
    Y1,
    Y2,
    fit_idx,
    val_idx,
    active1,
    active2,
    device,
    epochs,
    seed,
    monitor_every=5,
):
    """Joint multi-mouse training; returns best_epoch by mean inner_val FEV_wmean."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    def prep(Y, fit, active):
        mu = Y[fit].mean(0)
        sd = np.maximum(Y[fit].std(0), 1e-3)
        Yn = ((Y - mu) / sd).astype(np.float32)
        w = (sd / sd.mean()).astype(np.float32)
        # active over flat U*T using active on flattened... active is over flat from r2
        return Yn, mu, sd, w

    # active is flat over U*T
    Y1n, mu1, sd1, w1 = prep(Y1, fit_idx, active1)
    Y2n, mu2, sd2, w2 = prep(Y2, fit_idx, active2)

    Xt = torch.from_numpy(X).to(device)
    Y1t = torch.from_numpy(Y1n).to(device)
    Y2t = torch.from_numpy(Y2n).to(device)
    w1t = torch.from_numpy(w1).to(device)
    w2t = torch.from_numpy(w2).to(device)
    act1_t = torch.from_numpy(active1).to(device)
    act2_t = torch.from_numpy(active2).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    best_ep, best_score, best_state = 1, -1e9, None
    curve = []

    def eval_fev(idx):
        model.eval()
        with torch.no_grad():
            outs1, outs2 = [], []
            for i0 in range(0, len(idx), 128):
                xb = Xt[idx[i0 : i0 + 128]]
                p1, p2 = model(xb)
                outs1.append(p1.cpu().numpy())
                outs2.append(p2.cpu().numpy())
            p1 = np.concatenate(outs1, 0) * sd1 + mu1
            p2 = np.concatenate(outs2, 0) * sd2 + mu2
        # caller supplies r2/active externally via closure vars — return raw preds in original scale
        return p1, p2

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit_idx)
        total = 0.0
        for i0 in range(0, len(order), 64):
            ix = order[i0 : i0 + 64]
            xb = Xt[ix]
            # light Gaussian input noise
            xb = xb + torch.randn_like(xb) * 0.05
            y1 = Y1t[ix]
            y2 = Y2t[ix]
            p1, p2 = model(xb)
            loss = mouse_loss(p1, y1, w1t, act1_t, model.readout_m1) + mouse_loss(
                p2, y2, w2t, act2_t, model.readout_m2
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(ix)
        sched.step()
        if ep % monitor_every == 0 or ep == epochs or ep == 1:
            # FEV on val_idx using stored r2 — computed outside; here mean channel corr proxy
            model.eval()
            with torch.no_grad():
                p1, p2 = [], []
                for j0 in range(0, len(val_idx), 128):
                    xb = Xt[val_idx[j0 : j0 + 128]]
                    a, b = model(xb)
                    p1.append(a.cpu().numpy())
                    p2.append(b.cpu().numpy())
                p1 = np.concatenate(p1, 0)
                p2 = np.concatenate(p2, 0)
                # corr in normalized space
                c1 = float(np.nanmean(corr_col(p1.reshape(len(val_idx), -1), Y1n[val_idx].reshape(len(val_idx), -1))[active1]))
                c2 = float(np.nanmean(corr_col(p2.reshape(len(val_idx), -1), Y2n[val_idx].reshape(len(val_idx), -1))[active2]))
                # train corr
                tr_s = rng.choice(fit_idx, size=min(256, len(fit_idx)), replace=False)
                t1, t2 = [], []
                for j0 in range(0, len(tr_s), 128):
                    xb = Xt[tr_s[j0 : j0 + 128]]
                    a, b = model(xb)
                    t1.append(a.cpu().numpy())
                    t2.append(b.cpu().numpy())
                t1 = np.concatenate(t1, 0)
                t2 = np.concatenate(t2, 0)
                ct1 = float(np.nanmean(corr_col(t1.reshape(len(tr_s), -1), Y1n[tr_s].reshape(len(tr_s), -1))[active1]))
                ct2 = float(np.nanmean(corr_col(t2.reshape(len(tr_s), -1), Y2n[tr_s].reshape(len(tr_s), -1))[active2]))
            score = 0.5 * (c1 + c2)
            curve.append(dict(ep=ep, loss=total / len(fit_idx), train_corr=(ct1 + ct2) / 2, val_corr=score))
            log(f"  ep{ep}/{epochs} loss={total/len(fit_idx):.4f} train_corr={0.5*(ct1+ct2):.4f} val_corr={score:.4f}")
            if score > best_score:
                best_score = score
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    stats = dict(mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2)
    return best_ep, best_score, curve, stats


@torch.no_grad()
def predict_all(model, X, stats, device, bs=128):
    model.eval()
    Xt = torch.from_numpy(X).to(device)
    o1, o2 = [], []
    for i0 in range(0, len(X), bs):
        p1, p2 = model(Xt[i0 : i0 + bs])
        o1.append(p1.cpu().numpy())
        o2.append(p2.cpu().numpy())
    Y1 = np.concatenate(o1, 0) * stats["sd1"] + stats["mu1"]
    Y2 = np.concatenate(o2, 0) * stats["sd2"] + stats["mu2"]
    return Y1.astype(np.float32), Y2.astype(np.float32)


def refit_fixed_epochs(model, X, Y1, Y2, fit_idx, active1, active2, device, epochs, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    mu1 = Y1[fit_idx].mean(0)
    sd1 = np.maximum(Y1[fit_idx].std(0), 1e-3)
    mu2 = Y2[fit_idx].mean(0)
    sd2 = np.maximum(Y2[fit_idx].std(0), 1e-3)
    Y1n = ((Y1 - mu1) / sd1).astype(np.float32)
    Y2n = ((Y2 - mu2) / sd2).astype(np.float32)
    w1 = (sd1 / sd1.mean()).astype(np.float32)
    w2 = (sd2 / sd2.mean()).astype(np.float32)
    Xt = torch.from_numpy(X).to(device)
    Y1t = torch.from_numpy(Y1n).to(device)
    Y2t = torch.from_numpy(Y2n).to(device)
    w1t = torch.from_numpy(w1).to(device)
    w2t = torch.from_numpy(w2).to(device)
    act1_t = torch.from_numpy(active1).to(device)
    act2_t = torch.from_numpy(active2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(fit_idx)
        for i0 in range(0, len(order), 64):
            ix = order[i0 : i0 + 64]
            xb = Xt[ix] + torch.randn_like(Xt[ix]) * 0.05
            p1, p2 = model(xb)
            loss = mouse_loss(p1, Y1t[ix], w1t, act1_t, model.readout_m1) + mouse_loss(
                p2, Y2t[ix], w2t, act2_t, model.readout_m2
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        if ep % 10 == 0 or ep == epochs:
            log(f"  refit seed={seed} ep{ep}/{epochs}")
    return dict(mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2)


def main():
    t_all = time.time()
    report = dict(experiment="EXP109_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False)

    print("=== PRE-RUN CODE PRINT ===", flush=True)
    print_snip(
        ROOT / "siclink/exp109_e2e_v1_twin/model.py",
        "def forward(self, F_core",
        14,
        "(a) FreeNormSpatialMaskReadout.forward L2 M_hat",
    )
    print_snip(
        ROOT / "scripts/run_exp109_tl_final.py",
        "p1, p2 = model(xb)",
        12,
        "(b) joint multi-mouse batch loss_m1+loss_m2",
    )
    print_snip(
        ROOT / "siclink/exp109_e2e_v1_twin/score.py",
        "def score_precision_Y",
        18,
        "(c) 482-glyph standalone Σ⁻¹ scorer",
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp = ((img[ids] >= 128) * 1.0).astype(np.float32)

    rng = np.random.default_rng(104)
    perm = rng.permutation(2408)
    fev_val = perm[:482]
    fev_tr = perm[482:]
    assert len(fev_tr) == 1926 and len(fev_val) == 482
    assert set(fev_tr).isdisjoint(set(fev_val))

    # Stage A inner split of fev_tr
    rng_in = np.random.default_rng(109)
    p2 = rng_in.permutation(fev_tr)
    inner_val = p2[:192]
    inner_fit = p2[192:]
    assert len(inner_fit) == 1734 and len(inner_val) == 192
    assert set(inner_fit).isdisjoint(set(inner_val))
    log(f"disjoint OK fev_tr/val={len(fev_tr)}/{len(fev_val)} inner_fit/val={len(inner_fit)}/{len(inner_val)}")

    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}
    ker = np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)
    K = np.asarray(ker["K_tt"], np.float64)
    lam = float(np.asarray(ker["lam"]))
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]

    # Y targets (s1 FEV parity with EXP104/107)
    Y = {}
    Yreps = {}
    Y4 = {}
    active = {}
    r2 = {}
    for m in MICE:
        Ys1, reps = extract_Y_UT([raw[m][0]])
        Y[m] = Ys1
        Yreps[m] = reps
        Y4[m], _ = extract_Y_UT([raw[m][3]])
        G, U, T = Ys1.shape
        y01 = reps[:, :2].mean(1).reshape(G, -1)
        y23 = reps[:, 2:].mean(1).reshape(G, -1)
        r2[m] = corr_col(y01, y23)
        active[m] = r2[m] >= 0.05
        log(f"{m} U={U} active={active[m].mean()*100:.1f}%")

    # Base KRR parity
    base = {}
    for m in MICE:
        Yf = Y[m].reshape(len(Y[m]), -1)
        yhat = krr_predict_idx(Yf, K, lam, fev_tr, fev_val)
        med, wmean, _ = fev_metrics(yhat, Yf[fev_val], r2[m], active[m])
        r_s4 = float(np.nanmean(corr_col(yhat, Y4[m].reshape(len(Y4[m]), -1)[fev_val])[active[m]]))
        err = abs(wmean - BASE_TARGET[m])
        assert err < 1e-4, (m, wmean, err)
        # also train FEV diagnostic
        yhat_tr = krr_predict_idx(Yf, K, lam, fev_tr, fev_tr)
        _, tr_w, _ = fev_metrics(yhat_tr, Yf[fev_tr], r2[m], active[m])
        base[m] = dict(FEV_med=med, FEV_wmean=wmean, train_FEV_wmean=tr_w, cross_r_s4=r_s4, yhat_val=yhat)
        log(f"{m} Base_exp74_KRR FEV_wmean={wmean:.4f} (|err|={err:.2e}) PASS")

    # X_img
    t_x = time.time()
    cache_x = CACHE / "X_img_f0.npz"
    if cache_x.exists():
        X = np.load(cache_x)["X"]
        log(f"loaded X_img {X.shape}")
    else:
        X = build_X_img(crisp, fev_tr)
        np.savez_compressed(cache_x, X=X)
        log(f"built X_img {X.shape} wall={time.time()-t_x:.1f}s")

    # Model + gates
    model = JointMultiMouseTwin(U1=Y["mice1"].shape[1], U2=Y["mice2"].shape[1], T=N_WIN).to(device)
    n_params = model.n_params()
    assert 170_000 <= n_params <= 320_000, n_params
    assert not any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules())
    log(f"n_params={n_params} zero_batchnorm=PASS")

    sta1 = sta_masks_12(X, Y["mice1"], fev_tr)
    sta2 = sta_masks_12(X, Y["mice2"], fev_tr)
    model.init_sta(sta1, sta2)

    # ── Stage A ──
    tA = time.time()
    ep_cache = OUT / "best_epoch.json"
    pred_cache = CACHE / "stage_b_preds.npz"
    curve = []
    if pred_cache.exists() and ep_cache.exists():
        best_ep = int(json.loads(ep_cache.read_text())["best_epoch"])
        z = np.load(pred_cache)
        pred_1seed = {"mice1": z["p1_s109"], "mice2": z["p2_s109"]}
        pred_3 = {"mice1": z["p1_3seed"], "mice2": z["p2_3seed"]}
        median_rf = float(z["median_rf"])
        log(f"loaded cached Stage A/B best_epoch={best_ep} median_rf={median_rf:.3f}")
    else:
        if ep_cache.exists():
            best_ep = int(json.loads(ep_cache.read_text())["best_epoch"])
            log(f"Stage A cache hit best_epoch={best_ep} — skip retrain")
        else:
            log("Stage A: epoch lock on inner 1734/192")
            best_ep, best_score, curve, _ = train_joint(
                model,
                X,
                Y["mice1"],
                Y["mice2"],
                inner_fit,
                inner_val,
                active["mice1"],
                active["mice2"],
                device,
                epochs=80,
                seed=109,
                monitor_every=5,
            )
            ep_cache.write_text(json.dumps(dict(best_epoch=best_ep, best_score=best_score)))
            log(f"Stage A locked best_epoch={best_ep} val_corr={best_score:.4f} wall={time.time()-tA:.1f}s")

        # ── Stage B ──
        tB = time.time()
        seeds = (109, 110, 111)
        preds = {m: [] for m in MICE}
        rf_ratios = []
        pred_1seed = None
        for seed in seeds:
            log(f"Stage B refit seed={seed} epochs={best_ep}")
            model_s = JointMultiMouseTwin(U1=Y["mice1"].shape[1], U2=Y["mice2"].shape[1], T=N_WIN).to(device)
            model_s.init_sta(sta1, sta2)
            stats = refit_fixed_epochs(
                model_s,
                X,
                Y["mice1"],
                Y["mice2"],
                fev_tr,
                active["mice1"],
                active["mice2"],
                device,
                epochs=best_ep,
                seed=seed,
            )
            p1, p2 = predict_all(model_s, X, stats, device)
            preds["mice1"].append(p1)
            preds["mice2"].append(p2)
            rf_ratios.append(
                0.5
                * (
                    model_s.readout_m1.median_rf_l1_ratio()
                    + model_s.readout_m2.median_rf_l1_ratio()
                )
            )
            if seed == 109:
                pred_1seed = {"mice1": p1, "mice2": p2}
        pred_3 = {m: np.mean(preds[m], 0).astype(np.float32) for m in MICE}
        median_rf = float(np.median(rf_ratios))
        np.savez_compressed(
            pred_cache,
            p1_s109=pred_1seed["mice1"],
            p2_s109=pred_1seed["mice2"],
            p1_3seed=pred_3["mice1"],
            p2_3seed=pred_3["mice2"],
            median_rf=median_rf,
        )
        log(f"Stage B wall={time.time()-tB:.1f}s median_rf_l1_ratio={median_rf:.3f}")

    # ── Table 1 FEV ──
    def pack_fev(name, pred):
        row = {}
        for m in MICE:
            Yf = Y[m].reshape(len(Y[m]), -1)
            Ph = pred[m].reshape(len(pred[m]), -1)
            med_v, w_v, _ = fev_metrics(Ph[fev_val], Yf[fev_val], r2[m], active[m])
            _, w_tr, _ = fev_metrics(Ph[fev_tr], Yf[fev_tr], r2[m], active[m])
            r_s4 = float(np.nanmean(corr_col(Ph[fev_val], Y4[m].reshape(len(Y4[m]), -1)[fev_val])[active[m]]))
            row[m] = dict(
                train_FEV_wmean=w_tr,
                FEV_med=med_v,
                FEV_wmean=w_v,
                delta=w_v - base[m]["FEV_wmean"],
                cross_r_s4=r_s4,
            )
        return row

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
        "EXP109_1seed": pack_fev("1", pred_1seed),
        "EXP109_3seed": pack_fev("3", pred_3),
    }

    print("\n-- Table 1 Unseen-Glyph FEV (482) --", flush=True)
    print(
        f"{'model':16s} | {'m1 train/med/wmean (Δ)':28s} | {'m2 train/med/wmean (Δ)':28s} | "
        f"{'m1_r_s4':8s} | {'m2_r_s4':8s}",
        flush=True,
    )
    for name, row in table1.items():
        m1, m2 = row["mice1"], row["mice2"]
        print(
            f"{name:16s} | {m1['train_FEV_wmean']:.3f}/{m1['FEV_med']:.3f}/{m1['FEV_wmean']:.3f} ({m1['delta']:+.3f}) | "
            f"{m2['train_FEV_wmean']:.3f}/{m2['FEV_med']:.3f}/{m2['FEV_wmean']:.3f} ({m2['delta']:+.3f}) | "
            f"{m1['cross_r_s4']:8.3f} | {m2['cross_r_s4']:8.3f}",
            flush=True,
        )

    # ── Table 2 standalone 482 retrieval ──
    yloc = np.arange(482)

    # cov from s1 reps on fev_tr
    covs = {}
    for m in MICE:
        reps = Yreps[m].reshape(2408, 4, -1)  # G,R,D
        covs[m] = fit_cov_from_Y(reps[fev_tr])

    # queries
    Q_s123 = {}
    Q_s4 = {}
    for m in MICE:
        ys = []
        for s in range(3):
            Ys, _ = extract_Y_UT([raw[m][s]])
            ys.append(Ys)
        Q_s123[m] = np.mean(ys, 0)
        Q_s4[m] = Y4[m]

    # freeze center/scale on fev_tr queries for exact row-perm equivariance
    cs = {}
    for m in MICE:
        qtr = Q_s123[m].reshape(2408, -1)[fev_tr]
        center = qtr.mean(0)
        scale = np.maximum((qtr - center).std(0), 0.08)
        cs[m] = (center, scale)

    def score_arm(templates_by_mouse, queries_by_mouse, tag):
        out = {}
        for m in MICE:
            tmpl = templates_by_mouse[m].reshape(2408, -1)[fev_val]
            qry = queries_by_mouse[m].reshape(2408, -1)[fev_val]
            center, scale = cs[m]
            if tag == "CrossDay_s4":
                qtr = queries_by_mouse[m].reshape(2408, -1)[fev_tr]
                center = qtr.mean(0)
                scale = np.maximum((qtr - center).std(0), 0.08)
            L = score_precision_Y(qry, tmpl, covs[m]["cov"], center=center, scale=scale)
            if tag == "WithinDay_s123" and m == "mice1":
                perm = np.random.default_rng(0).permutation(482)
                Lp = score_precision_Y(qry[perm], tmpl, covs[m]["cov"], center=center, scale=scale)
                diff = float(np.max(np.abs(Lp - L[perm])))
                report.setdefault("gates", {})["row_perm_max_diff"] = diff
                assert diff < 1e-4, diff
                log(f"row_perm_max_diff={diff:.2e}")
            h, _ = hybrid_sub(L, fev_val, ids, util, S)
            out[m] = dict(hybrid_S=h, **topk_local(L, yloc), L=L)
        return out

    # Base templates = KRR preds on all glyphs via full predict
    base_tmpl = {}
    for m in MICE:
        Yf = Y[m].reshape(2408, -1)
        # predict fev_val only already have; for templates need val predictions
        base_tmpl[m] = np.zeros_like(Yf)
        base_tmpl[m][fev_val] = base[m]["yhat_val"]

    exp_tmpl = {m: pred_3[m].reshape(2408, -1) for m in MICE}

    table2 = {}
    for eval_name, Q in (("WithinDay_s123", Q_s123), ("CrossDay_s4", Q_s4)):
        table2[eval_name] = {
            "Base_exp74_KRR": score_arm(base_tmpl, Q, eval_name),
            "EXP109_3seed": score_arm(exp_tmpl, Q, eval_name),
        }

    # NegCtrl shuffle EXP109 templates
    neg = {}
    for m in MICE:
        tmpl = exp_tmpl[m][fev_val].copy()
        rng_n = np.random.default_rng(109)
        tmpl = tmpl[rng_n.permutation(482)]
        qry = Q_s123[m].reshape(2408, -1)[fev_val]
        center, scale = cs[m]
        L = score_precision_Y(qry, tmpl, covs[m]["cov"], center=center, scale=scale)
        h, _ = hybrid_sub(L, fev_val, ids, util, S)
        assert h <= 20.0, (m, h)
        neg[m] = dict(hybrid_S=h, **topk_local(L, yloc))
        log(f"NegCtrl_Shuffled {m} hybrid_S={h:.2f} (<=20 PASS)")
    table2["NegCtrl_Shuffled"] = {"EXP109_3seed": neg}

    print("\n-- Table 2 Standalone 482 Retrieval OCF --", flush=True)
    print(
        f"{'eval_set':18s} | {'model':16s} | {'m1 Top1/R20/hS':22s} | {'m2 Top1/R20/hS':22s} | {'mean_hS (Δ)':14s}",
        flush=True,
    )
    for eval_name in ("WithinDay_s123", "CrossDay_s4"):
        for model_name in ("Base_exp74_KRR", "EXP109_3seed"):
            m1 = table2[eval_name][model_name]["mice1"]
            m2 = table2[eval_name][model_name]["mice2"]
            mean_h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
            base_mean = 0.5 * (
                table2[eval_name]["Base_exp74_KRR"]["mice1"]["hybrid_S"]
                + table2[eval_name]["Base_exp74_KRR"]["mice2"]["hybrid_S"]
            )
            dlt = mean_h - base_mean
            print(
                f"{eval_name:18s} | {model_name:16s} | "
                f"{m1['Top1_pct']:5.2f}/{m1['R20_pct']:5.2f}/{m1['hybrid_S']:6.2f} | "
                f"{m2['Top1_pct']:5.2f}/{m2['R20_pct']:5.2f}/{m2['hybrid_S']:6.2f} | "
                f"{mean_h:6.2f} ({dlt:+.2f})",
                flush=True,
            )
    m1n, m2n = neg["mice1"], neg["mice2"]
    print(
        f"{'NegCtrl_Shuffled':18s} | {'EXP109_3seed':16s} | "
        f"{m1n['Top1_pct']:5.2f}/{m1n['R20_pct']:5.2f}/{m1n['hybrid_S']:6.2f} | "
        f"{m2n['Top1_pct']:5.2f}/{m2n['R20_pct']:5.2f}/{m2n['hybrid_S']:6.2f} | "
        f"{0.5*(m1n['hybrid_S']+m2n['hybrid_S']):6.2f}",
        flush=True,
    )

    # Verdict
    d1 = table1["EXP109_3seed"]["mice1"]["delta"]
    d2 = table1["EXP109_3seed"]["mice2"]["delta"]
    hs_w_base = 0.5 * (
        table2["WithinDay_s123"]["Base_exp74_KRR"]["mice1"]["hybrid_S"]
        + table2["WithinDay_s123"]["Base_exp74_KRR"]["mice2"]["hybrid_S"]
    )
    hs_w_exp = 0.5 * (
        table2["WithinDay_s123"]["EXP109_3seed"]["mice1"]["hybrid_S"]
        + table2["WithinDay_s123"]["EXP109_3seed"]["mice2"]["hybrid_S"]
    )
    hs_c_base = 0.5 * (
        table2["CrossDay_s4"]["Base_exp74_KRR"]["mice1"]["hybrid_S"]
        + table2["CrossDay_s4"]["Base_exp74_KRR"]["mice2"]["hybrid_S"]
    )
    hs_c_exp = 0.5 * (
        table2["CrossDay_s4"]["EXP109_3seed"]["mice1"]["hybrid_S"]
        + table2["CrossDay_s4"]["EXP109_3seed"]["mice2"]["hybrid_S"]
    )
    beat_fev = d1 >= 0.02 and d2 >= 0.02
    beat_hs = (hs_w_exp > hs_w_base) and (hs_c_exp > hs_c_base)
    verdict = "GO_SCALE_T2T3" if (beat_fev and beat_hs) else "KILL"
    print(f"\nVERDICT = {verdict}  (FEV_both+0.02={beat_fev} hybrid_S_both={beat_hs})", flush=True)

    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k != "L" and k != "yhat_val"}
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o

    report.update(
        dict(
            gates=dict(
                Base_exp74_KRR_parity={m: base[m]["FEV_wmean"] for m in MICE},
                zero_batchnorm=True,
                disjoint_asserts=True,
                n_params=n_params,
                locked_best_epoch=best_ep,
                row_perm_max_diff=report.get("gates", {}).get("row_perm_max_diff"),
                median_rf_l1_ratio=median_rf,
            ),
            stage_a_curve=curve,
            table1=table1,
            table2=clean(table2),
            verdict=verdict,
            wall_total=time.time() - t_all,
        )
    )
    out = OUT / "REPORT_exp109_tl.json"
    out.write_text(json.dumps(clean(report), indent=2))
    print(f"\n=== STOP wall={report['wall_total']:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
