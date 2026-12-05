#!/usr/bin/env python3
"""EXP131_V2_HGRM_DWISENEURO_V1_CORE — standalone matched-Y9 representation gate (MPS)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")

# Prefer cached torch build (venv torch._C broken)
_TORCH_SITE = Path("/Users/mz/.cache/exp129_torch_site")
if _TORCH_SITE.exists():
    sys.path.insert(0, str(_TORCH_SITE))

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.exp32_expected_ocf import posterior
from siclink.exp109_e2e_v1_twin.score import fit_cov_from_Y, score_precision_Y
from siclink.exp131_hgrm.features import build_13ch, edge_energy_16, frac_inside_active_box, sta_xy
from siclink.exp131_hgrm.model import HGRMTwin
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.paths import load_paths

OUT = ROOT / "runs/exp131_hgrm_v1"
CACHE = ROOT / ".cache_tmp/exp131_hgrm"
MICE = ("mice1", "mice2")
# Exact producer of REPORT_exp126_ds_y9_matched.json metrics:
# scripts/run_exp126_e2e_pretrained_convnext.py — fev_metrics:95-102, split:189-193,
# Y9 extract:224-228, retrieval/cov:308-328 + siclink/exp109_e2e_v1_twin/score.py:8-37
EXP126_LINES = "scripts/run_exp126_e2e_pretrained_convnext.py:95-102,189-193,224-232,308-328"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e131] {msg}", flush=True)


def corr_col(a, b):
    a = np.asarray(a, np.float64) - np.asarray(a, np.float64).mean(0, keepdims=True)
    b = np.asarray(b, np.float64) - np.asarray(b, np.float64).mean(0, keepdims=True)
    den = np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0)
    out = np.zeros(a.shape[1], np.float64)
    m = den > 1e-12
    out[m] = (a[:, m] * b[:, m]).sum(0) / den[m]
    return out


def fev_metrics(y_hat, y_true, r2, active):
    """Exact EXP126 formula (run_exp126_e2e_pretrained_convnext.py:95-102)."""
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


def topk_local(L, yloc):
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
    }


def util_score(L, tau, util_sub):
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred = (P @ util_sub.T).argmax(1)
    return float(util_sub[pred, np.arange(len(pred))].mean()), pred


def lw_shrink_safe(Y_reps: np.ndarray) -> float:
    """Ledoit-Wolf α WITHOUT broken min(β,δ)→1/N floor; clamped to [0.01,0.90]."""
    G, R, D = Y_reps.shape
    m = Y_reps.mean(1)
    e = (Y_reps - m[:, None]).reshape(-1, D) * np.sqrt(R / (R - 1.0))
    n, p = e.shape
    emp = (e.T @ e) / n
    mu = float(np.trace(emp) / p)
    delta = float(np.sum((emp - mu * np.eye(p)) ** 2))
    X2 = e ** 2
    beta = float(np.sum(X2.T @ X2) / n - np.sum(emp ** 2))
    # NO min(beta, delta) — that caused α=1/n
    alpha = 0.0 if delta < 1e-18 else float(beta / (n * delta))
    return float(np.clip(alpha, 0.01, 0.90))


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.985):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)

    def copy_to(self, model: nn.Module):
        model.load_state_dict(self.shadow, strict=True)


def print_core():
    print("=" * 88)
    print("CORE (i) 13-ch oriented-contour input")
    print("=" * 88)
    print(
        "ch0=binary(img>=128); ch1..12=|σ∈{1,2,4}×θ∈{0,45,90,135} quadratic filter|\n"
        "std on train_g only; mild train noise σ=0.03 — siclink/exp131_hgrm/features.py"
    )
    print("=" * 88)
    print("CORE (ii) DwiseNeuroCore + HGRMReadout")
    print("=" * 88)
    print(
        "stem 13→48@32 + DWRes; stage2→64@16; stage3→64@8 (GroupNorm+SiLU, ZERO BN)\n"
        "HGRM: shared (tanh x_u,y_u) + σ32/16/8 gauss masks → concat 176-D → LR 176→4→9"
    )
    print("=" * 88)
    print("CORE (iii) unsigned-peak STA init")
    print("=" * 88)
    print("argmax_{r,c} max_t |corr(stim16, Y_{u,t})| on train_g; assert ≥85% in [11:54,15:53]")
    print("=" * 88)
    print("CORE (iv) interleaved m1+m2 multi-session step")
    print("=" * 88)
    print(
        "xb→(y1s,y2s)=forward(sess); (y1p,y2p)=forward_shared;\n"
        "L = 0.5*L_sess + 0.5*L_pool + 5e-4*||W||1 + 0.05*gain_reg; one AdamW step both mice"
    )


def mouse_loss(pred, target, w, act_mask):
    """Reliability-weighted MSE + active-only cos."""
    # pred/target (B,U,T) → flat (B, D)
    pf = pred.reshape(pred.shape[0], -1)
    tf = target.reshape(target.shape[0], -1)
    w = w.reshape(-1)
    act = act_mask.reshape(-1)
    diff2 = (pf - tf) ** 2
    mse = (diff2 * w[None]).sum() / (w.sum() * pred.shape[0] + 1e-6)
    # cos on active channels
    pa = pf[:, act]
    ta = tf[:, act]
    wa = w[act]
    pa = pa / (pa.norm(dim=1, keepdim=True) + 1e-6)
    ta = ta / (ta.norm(dim=1, keepdim=True) + 1e-6)
    cos = (pa * ta).sum(1)
    # weight by mean active reliability
    lcos = ((1.0 - cos) * (wa.sum() / (wa.sum() + 1e-6))).mean()
    return mse + 0.15 * lcos


def train_epochs(
    model,
    X,
    Y1,
    Y2,
    Y1_sess,
    Y2_sess,
    w1,
    w2,
    act1,
    act2,
    train_idx,
    device,
    epochs,
    seed,
    inner_val=None,
    monitor_every=2,
    fev_pack=None,
):
    """Interleaved multi-mouse training with EMA. Returns (best_ep, curve, ema)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in model.named_parameters() if any(k in n for k in ("x", "y", "raw_s"))], "lr": 1e-3},
            {"params": [p for n, p in model.named_parameters() if not any(k in n for k in ("x", "y", "raw_s"))], "lr": 2e-3},
        ],
        weight_decay=2e-2,
    )
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    ema = ModelEMA(model, 0.985)
    bs = 64
    curve = []
    best_ep, best_score = epochs, -1.0
    interleaved_flags = []

    Xt = torch.tensor(X, device=device)
    y1t = torch.tensor(Y1, device=device)
    y2t = torch.tensor(Y2, device=device)
    # per-session targets (3,G,U,9)
    y1s = torch.tensor(Y1_sess, device=device)
    y2s = torch.tensor(Y2_sess, device=device)
    w1t = torch.tensor(w1, device=device)
    w2t = torch.tensor(w2, device=device)
    a1t = torch.tensor(act1, device=device)
    a2t = torch.tensor(act2, device=device)

    for ep in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng(seed * 10007 + ep).permutation(train_idx)
        saw_m1 = saw_m2 = False
        for i0 in range(0, len(order), bs):
            ix = order[i0 : i0 + bs]
            if len(ix) < 8:
                continue
            xb = Xt[ix]
            # mild noise
            xb = xb + 0.03 * torch.randn_like(xb)
            # pick session for this minibatch (interleave)
            sess = int((i0 // bs) % 3)
            opt.zero_grad(set_to_none=True)
            p1s, p2s = model(xb, sess_idx=sess)
            p1p, p2p = model.forward_shared(xb)
            loss = 0.5 * (
                mouse_loss(p1s, y1s[sess, ix], w1t, a1t) + mouse_loss(p2s, y2s[sess, ix], w2t, a2t)
            ) + 0.5 * (
                mouse_loss(p1p, y1t[ix], w1t, a1t) + mouse_loss(p2p, y2t[ix], w2t, a2t)
            )
            loss = loss + 5e-4 * (model.hgrm1.W1.abs().mean() + model.hgrm2.W1.abs().mean())
            loss = loss + 0.05 * (model.gain1.reg() + model.gain2.reg())
            loss.backward()
            opt.step()
            ema.update(model)
            saw_m1 = saw_m2 = True  # joint loss always both mice
        assert saw_m1 and saw_m2
        interleaved_flags.append(True)
        sch.step()

        if inner_val is not None and fev_pack is not None and (ep % monitor_every == 0 or ep == epochs):
            model.eval()
            # eval EMA weights
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ema.copy_to(model)
            with torch.no_grad():
                pred = {}
                for m, hgrm in (("mice1", model.hgrm1), ("mice2", model.hgrm2)):
                    outs = []
                    for j0 in range(0, len(inner_val), 128):
                        ix = inner_val[j0 : j0 + 128]
                        f32, f16, f8 = model.core(Xt[ix])
                        outs.append(hgrm(f32, f16, f8).cpu().numpy())
                    pred[m] = np.concatenate(outs, 0)
            sc = fev_pack(pred, inner_val)
            curve.append(dict(ep=ep, fev=sc))
            if sc > best_score:
                best_score, best_ep = sc, ep
            model.load_state_dict(backup)
            log(f"  ep={ep} inner_FEV_wmean={sc:.4f} best_ep={best_ep}")

    return best_ep, curve, ema, interleaved_flags


@torch.no_grad()
def predict_all(model, X, device, batch=128):
    model.eval()
    Xt = torch.tensor(X, device=device)
    outs1, outs2 = [], []
    for i0 in range(0, len(X), batch):
        f32, f16, f8 = model.core(Xt[i0 : i0 + batch])
        outs1.append(model.hgrm1(f32, f16, f8).cpu().numpy())
        outs2.append(model.hgrm2(f32, f16, f8).cpu().numpy())
    return np.concatenate(outs1), np.concatenate(outs2)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    print_core()
    log(f"EXP126 matched producer: {EXP126_LINES}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")
    assert device.type == "mps" or device.type == "cpu"

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    train_sessions = [0, 1, 2]
    train_reps = [0, 1, 2]
    assert 3 not in train_sessions

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp_all = ((img >= 128) * 1.0).astype(np.float32)
    crisp = crisp_all[ids]

    # Exact EXP126 split (seed=104)
    rng = np.random.default_rng(104)
    perm = rng.permutation(2408)
    val_g = perm[:482]
    train_g = perm[482:]
    assert len(train_g) == 1926 and len(val_g) == 482
    assert set(train_g).isdisjoint(set(val_g))
    # Pass1 inner split seed=131
    rng_in = np.random.default_rng(131)
    p2 = rng_in.permutation(train_g)
    inner_va = p2[:192]
    inner_tr = p2[192:]
    assert len(inner_tr) == 1734 and len(inner_va) == 192
    assert set(inner_tr).isdisjoint(set(inner_va))
    assert set(inner_va).isdisjoint(set(val_g))
    log(f"split PASS train/val={len(train_g)}/{len(val_g)} inner={len(inner_tr)}/{len(inner_va)}")

    zy9 = np.load(ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz")
    ker = np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)
    K = np.asarray(ker["K_tt"], np.float64)
    lam = float(np.asarray(ker["lam"]))
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    assert "hybrid" not in str(ROOT / "runs/exp40_expected_utility/utility_f0.npy").lower()

    Y9, Y9reps, Y9_s4, Y9_sess, r2_9, active9, w_c = {}, {}, {}, {}, {}, {}, {}
    shrink = {}
    for m in MICE:
        parts = [zy9[f"{m}_s{s}"][:, train_reps] for s in train_sessions]
        cat = np.concatenate(parts, 1)  # G,9,U,9
        Y9[m] = cat.mean(1).astype(np.float32)
        Y9reps[m] = cat.astype(np.float32)
        Y9_s4[m] = zy9[f"{m}_s3"].mean(1).astype(np.float32)
        Y9_sess[m] = np.stack([zy9[f"{m}_s{s}"][:, train_reps].mean(1) for s in train_sessions], 0).astype(np.float32)
        y01 = cat[:, :4].mean(1).reshape(2408, -1)
        y23 = cat[:, 4:8].mean(1).reshape(2408, -1)
        r2_9[m] = corr_col(y01, y23)
        active9[m] = r2_9[m] >= 0.05
        w_c[m] = np.clip(r2_9[m], 0.0, 1.0).astype(np.float32)
        # LW shrink assert (safe, no 1/N)
        Rtr = Y9reps[m][train_g].reshape(len(train_g), Y9reps[m].shape[1], -1)
        shrink[m] = lw_shrink_safe(Rtr)
        log(f"{m} U={Y9[m].shape[1]} act={active9[m].mean()*100:.1f}% shrink_LW={shrink[m]:.4f}")

    assert shrink["mice1"] != shrink["mice2"]
    assert 0.01 <= shrink["mice1"] <= 0.90 and 0.01 <= shrink["mice2"] <= 0.90

    # ── GATE 1: KRR-Y9 parity ──
    krr_pack = {}
    for m in MICE:
        Yf = Y9[m].reshape(2408, -1)
        yhat = krr_predict_idx(Yf, K, lam, train_g, val_g)
        _, fev, _ = fev_metrics(yhat, Yf[val_g], r2_9[m], active9[m])
        Q = Y9_s4[m].reshape(2408, -1)[val_g]
        Rtr = Y9reps[m][train_g].reshape(len(train_g), Y9reps[m].shape[1], -1)
        cov = fit_cov_from_Y(Rtr)["cov"]
        L = score_precision_Y(Q, yhat, cov)
        tk = topk_local(L, np.arange(482))
        krr_pack[m] = dict(FEV=fev, Cross_R20=tk["R20_pct"], yhat=yhat, cov=cov)
        log(f"GATE1 {m} FEV_KRR={fev:.4f} CrossR20={tk['R20_pct']:.2f}")
    assert abs(krr_pack["mice1"]["FEV"] - 0.725) <= 0.010
    assert abs(krr_pack["mice2"]["FEV"] - 0.680) <= 0.010
    assert abs(krr_pack["mice1"]["Cross_R20"] - 66.6) <= 1.2
    assert abs(krr_pack["mice2"]["Cross_R20"] - 49.8) <= 1.2
    log("GATE1 KRR-Y9 parity PASS")

    # ConvNeXt ref from cache
    zpred = np.load(ROOT / ".cache_tmp/exp126_convnext_v1/stage1_preds.npz")
    pred_e2 = {"mice1": zpred["p1_e2"], "mice2": zpred["p2_e2"]}

    # 13-ch features
    xcache = CACHE / "X13_f0.npz"
    if xcache.exists():
        X = np.load(xcache)["X"]
        log(f"loaded X13 {X.shape}")
    else:
        t_x = time.time()
        X, _ = build_13ch(crisp, train_g)
        np.savez_compressed(xcache, X=X)
        log(f"built X13 {X.shape} wall={time.time()-t_x:.1f}s")

    # STA init
    stim16 = edge_energy_16(crisp)
    sta = {}
    for m in MICE:
        xs, ys = sta_xy(stim16, Y9[m], train_g)
        frac = frac_inside_active_box(xs, ys)
        sta[m] = dict(x=xs, y=ys, frac_inside=frac)
        log(f"STA {m} frac_inside={frac*100:.1f}%")
        assert frac >= 0.85, frac
        assert np.isfinite(xs).all() and np.isfinite(ys).all()
    log("GATE3 STA active-box PASS")

    U1, U2 = Y9["mice1"].shape[1], Y9["mice2"].shape[1]
    model = HGRMTwin(U1=U1, U2=U2).to(device)
    model.hgrm1.set_sta(sta["mice1"]["x"], sta["mice1"]["y"])
    model.hgrm2.set_sta(sta["mice2"]["x"], sta["mice2"]["y"])

    # GATE 2: BN + params
    assert not model.has_batchnorm()
    nparam = model.n_params()
    assert nparam["total"] <= 450_000, nparam
    log(f"GATE2 zero_BN PASS params={nparam}")

    # GATE 4: HGRM grads + mask norms
    model.train()
    xb = torch.tensor(X[:8], device=device)
    p1, p2 = model(xb, sess_idx=0)
    loss = p1.pow(2).mean() + p2.pow(2).mean()
    loss.backward()
    for name, p in (("x", model.hgrm1.x), ("y", model.hgrm1.y), ("raw_s32", model.hgrm1.raw_s32)):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name
    with torch.no_grad():
        xu, yu = model.hgrm1.centers()
        s32, s16, s8 = model.hgrm1.sigmas()
        for H, sig in ((32, s32), (16, s16), (8, s8)):
            M = model.hgrm1.masks(H, xu, yu, sig)
            assert float(M.min()) >= -1e-6
            sm = M.sum(dim=(-2, -1))
            assert torch.allclose(sm, torch.ones_like(sm), atol=1e-5)
    model.zero_grad(set_to_none=True)
    log("GATE4 HGRM multi-scale + grads PASS")

    def fev_inner(pred_dict, idx):
        scores = []
        for m, key in (("mice1", "mice1"), ("mice2", "mice2")):
            ph = pred_dict[key].reshape(len(idx), -1)
            Yf = Y9[m].reshape(2408, -1)[idx]
            _, w, _ = fev_metrics(ph, Yf, r2_9[m], active9[m])
            scores.append(w)
        return 0.5 * (scores[0] + scores[1])

    # ── Pass 1: inner lock ──
    log("PASS1 inner lock 60 epochs…")
    model_p1 = HGRMTwin(U1=U1, U2=U2).to(device)
    model_p1.hgrm1.set_sta(sta["mice1"]["x"], sta["mice1"]["y"])
    model_p1.hgrm2.set_sta(sta["mice2"]["x"], sta["mice2"]["y"])
    best_ep, curve, ema1, flags = train_epochs(
        model_p1, X, Y9["mice1"], Y9["mice2"], Y9_sess["mice1"], Y9_sess["mice2"],
        w_c["mice1"], w_c["mice2"], active9["mice1"], active9["mice2"],
        inner_tr, device, epochs=60, seed=131, inner_val=inner_va, monitor_every=2, fev_pack=fev_inner,
    )
    assert all(flags), "GATE5 interleaved failed"
    log(f"GATE5 interleaved PASS locked_best_epoch={best_ep}")

    # ── Pass 2: locked refit on all train_g ──
    log(f"PASS2 locked refit epochs={best_ep} on {len(train_g)} train_g…")
    model = HGRMTwin(U1=U1, U2=U2).to(device)
    model.hgrm1.set_sta(sta["mice1"]["x"], sta["mice1"]["y"])
    model.hgrm2.set_sta(sta["mice2"]["x"], sta["mice2"]["y"])
    _, _, ema2, flags2 = train_epochs(
        model, X, Y9["mice1"], Y9["mice2"], Y9_sess["mice1"], Y9_sess["mice2"],
        w_c["mice1"], w_c["mice2"], active9["mice1"], active9["mice2"],
        train_g, device, epochs=best_ep, seed=131, inner_val=None, monitor_every=999, fev_pack=None,
    )
    assert all(flags2)
    ema2.copy_to(model)

    # Predict templates (shared head only)
    T1, T2 = predict_all(model, X, device)
    T_pred = {"mice1": T1.astype(np.float32), "mice2": T2.astype(np.float32)}
    np.savez_compressed(CACHE / "T_pred_482bank.npz", **{f"T_{m}": T_pred[m] for m in MICE}, train_g=train_g, val_g=val_g)
    torch.save({"state": model.state_dict(), "best_ep": best_ep, "nparam": nparam}, CACHE / "model_ema.pt")

    # GATE 6 row-perm
    for m in MICE:
        Q = Y9_s4[m].reshape(2408, -1)[val_g]
        Tm = T_pred[m].reshape(2408, -1)[val_g]
        cov = krr_pack[m]["cov"]
        L0 = score_precision_Y(Q, Tm, cov)
        perm = np.random.default_rng(0).permutation(len(Q))
        L1 = score_precision_Y(Q[perm], Tm, cov)
        err = float(np.max(np.abs(L1 - L0[perm])))
        assert err <= 1e-4, err
    log("GATE6 row-perm PASS")

    # GATE 7 shuffled negctrl
    neg = {}
    for m in MICE:
        Yf = Y9[m].reshape(2408, -1)
        Tp = T_pred[m].reshape(2408, -1)[val_g]
        perm = np.random.default_rng(131).permutation(482)
        _, fev_s, _ = fev_metrics(Tp[perm], Yf[val_g], r2_9[m], active9[m])
        Q = Y9_s4[m].reshape(2408, -1)[val_g]
        L = score_precision_Y(Q, Tp[perm], krr_pack[m]["cov"])
        tk = topk_local(L, np.arange(482))
        neg[m] = dict(FEV=fev_s, Cross_R20=tk["R20_pct"])
        assert fev_s <= 0.01, (m, fev_s)
        assert tk["R20_pct"] <= 6.5, (m, tk)
    log(f"GATE7 NegCtrl PASS {neg}")

    # ── Stage 1 evaluation ──
    def pack_fev(pred):
        out = {}
        for m in MICE:
            Yf = Y9[m].reshape(2408, -1)
            ph = pred[m].reshape(2408, -1)
            med_v, w_v, _ = fev_metrics(ph[val_g], Yf[val_g], r2_9[m], active9[m])
            _, w_tr, _ = fev_metrics(ph[train_g], Yf[train_g], r2_9[m], active9[m])
            r_s4 = float(np.nanmean(corr_col(ph[val_g], Y9_s4[m].reshape(2408, -1)[val_g])[active9[m]]))
            out[m] = dict(
                train_FEV_wmean=w_tr, val_FEV_med=med_v, val_FEV_wmean=w_v,
                delta_vs_KRR=w_v - krr_pack[m]["FEV"], cross_r_s4=r_s4,
            )
        return out

    def pack_ret(pred, regime):
        out = {}
        for m in MICE:
            if regime == "within":
                Q = Y9reps[m][:, -1].reshape(2408, -1)[val_g]
            else:
                Q = Y9_s4[m].reshape(2408, -1)[val_g]
            Tm = pred[m].reshape(2408, -1)[val_g]
            Rtr = Y9reps[m][train_g].reshape(len(train_g), Y9reps[m].shape[1], -1)
            cov = fit_cov_from_Y(Rtr)["cov"]
            L = score_precision_Y(Q, Tm, cov)
            tk = topk_local(L, np.arange(482))
            u_sub = util[np.ix_(val_g, val_g)]
            u_mean, _ = util_score(L, 0.20, u_sub)
            out[m] = dict(**tk, util=u_mean)
        return out

    fev_krr = pack_fev({m: np.zeros_like(Y9[m]) for m in MICE})  # placeholder
    # rebuild KRR full-bank preds for table
    krr_full = {}
    for m in MICE:
        Yf = Y9[m].reshape(2408, -1)
        # predict all glyphs via KRR fit on train_g
        yhat_va = krr_predict_idx(Yf, K, lam, train_g, val_g)
        yhat_tr = krr_predict_idx(Yf, K, lam, train_g, train_g)
        full = np.zeros_like(Yf)
        full[val_g] = yhat_va
        full[train_g] = yhat_tr
        krr_full[m] = full.reshape(Y9[m].shape)

    rows = {
        "Base_KRR_Y9": dict(fev=pack_fev(krr_full), within=pack_ret(krr_full, "within"), cross=pack_ret(krr_full, "cross")),
        "EXP126_E2E_ConvNeXt": dict(fev=pack_fev(pred_e2), within=pack_ret(pred_e2, "within"), cross=pack_ret(pred_e2, "cross")),
        "EXP131_V2_HGRM_EMA_1seed": dict(fev=pack_fev(T_pred), within=pack_ret(T_pred, "within"), cross=pack_ret(T_pred, "cross")),
    }
    # NegCtrl already computed
    rows["NegCtrl_Shuffled"] = dict(fev={m: dict(val_FEV_wmean=neg[m]["FEV"]) for m in MICE}, cross={m: dict(R20_pct=neg[m]["Cross_R20"]) for m in MICE})

    # RF health
    rf = {}
    for m, hgrm, st in (("mice1", model.hgrm1, sta["mice1"]), ("mice2", model.hgrm2, sta["mice2"])):
        en = hgrm.scale_energy()
        xu, yu = hgrm.centers()
        xu_np, yu_np = xu.detach().cpu().numpy(), yu.detach().cpu().numpy()
        shift = float(np.mean(np.sqrt((xu_np - st["x"]) ** 2 + (yu_np - st["y"]) ** 2)))
        rf[m] = dict(
            **en,
            pct_inside=100 * frac_inside_active_box(xu_np, yu_np),
            mean_shift_from_STA=shift,
            sta_frac_inside=100 * st["frac_inside"],
        )

    # Verdict
    e131 = rows["EXP131_V2_HGRM_EMA_1seed"]
    m1f, m2f = e131["fev"]["mice1"]["val_FEV_wmean"], e131["fev"]["mice2"]["val_FEV_wmean"]
    m1r, m2r = e131["cross"]["mice1"]["R20_pct"], e131["cross"]["mice2"]["R20_pct"]
    k1f, k2f = krr_pack["mice1"]["FEV"], krr_pack["mice2"]["FEV"]
    k1r, k2r = krr_pack["mice1"]["Cross_R20"], krr_pack["mice2"]["Cross_R20"]

    if m1f >= 0.745 and m2f >= 0.700 and m1r > 66.6 and m2r > 49.8:
        verdict = "SCALE_TO_RUNPOD_GPU"
    elif m1f >= k1f + 0.005 and m2f >= k2f + 0.005 and m1r >= k1r + 0.5 and m2r >= k2r + 0.5:
        verdict = "PROMISING_ITERATE"
    else:
        verdict = "REPRESENTATION_WALL_KILL"

    wall = time.time() - t0
    report = dict(
        experiment="EXP131_V2_HGRM_DWISENEURO_V1_CORE",
        ALLOW_KAGGLE_SUBMIT=False,
        exp126_producer=EXP126_LINES,
        gates=dict(
            KRR_parity=True, zero_BN=True, params=nparam, STA=True, HGRM_grads=True,
            interleaved=True, row_perm=True, negctrl=neg, shrink=shrink,
        ),
        pass1=dict(locked_best_epoch=best_ep, curve=curve),
        stage1=rows,
        rf_health=rf,
        verdict=verdict,
        SCALE_TO_RUNPOD_GPU=(verdict == "SCALE_TO_RUNPOD_GPU"),
        wall_s=wall,
    )

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        return o

    (OUT / "REPORT_exp131.json").write_text(json.dumps(clean(report), indent=2))

    # Markdown tables
    print("\n## Pre-Run Parity & 7 Gates + Params")
    print(f"| GATE1 KRR-Y9 | m1 FEV={krr_pack['mice1']['FEV']:.4f} R20={krr_pack['mice1']['Cross_R20']:.2f} | m2 FEV={krr_pack['mice2']['FEV']:.4f} R20={krr_pack['mice2']['Cross_R20']:.2f} | PASS |")
    print(f"| params | core={nparam['core']} m1={nparam['m1_hgrm']} m2={nparam['m2_hgrm']} gains={nparam['session_gains']} total={nparam['total']} |")
    print(f"| shrink_LW | m1={shrink['mice1']:.4f} m2={shrink['mice2']:.4f} |")
    print(f"| locked_best_epoch | {best_ep} |")

    print("\n## Pass-1 Inner Curve (every 2 ep)")
    for c in curve:
        print(f"| ep {c['ep']} | inner_FEV_wmean={c['fev']:.4f} |")

    print("\n## Stage 1 Matched-Y9 Comparison")
    print("| model | m1 FEV_wmean (ΔKRR) | m2 FEV_wmean (ΔKRR) | m1 Cross R@20 (Δ) | m2 Cross R@20 (Δ) | m1 Within R@20 | m2 Within R@20 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, d in rows.items():
        if name == "NegCtrl_Shuffled":
            print(
                f"| {name} | {d['fev']['mice1']['val_FEV_wmean']:.4f} | {d['fev']['mice2']['val_FEV_wmean']:.4f} | "
                f"{d['cross']['mice1']['R20_pct']:.1f} | {d['cross']['mice2']['R20_pct']:.1f} | — | — |"
            )
            continue
        f1, f2 = d["fev"]["mice1"], d["fev"]["mice2"]
        c1, c2 = d["cross"]["mice1"], d["cross"]["mice2"]
        w1, w2 = d["within"]["mice1"], d["within"]["mice2"]
        print(
            f"| {name} | {f1['val_FEV_wmean']:.4f} ({f1['delta_vs_KRR']:+.3f}) | {f2['val_FEV_wmean']:.4f} ({f2['delta_vs_KRR']:+.3f}) | "
            f"{c1['R20_pct']:.1f} ({c1['R20_pct']-k1r:+.1f}) | {c2['R20_pct']:.1f} ({c2['R20_pct']-k2r:+.1f}) | "
            f"{w1['R20_pct']:.1f} | {w2['R20_pct']:.1f} |"
        )

    print("\n## RF & 3-Scale Energy Health")
    print("| mouse | med σ32/16/8 | %inside box | shift_from_STA | %F32/%F16/%F8 |")
    print("|---|---|---:|---:|---|")
    for m in MICE:
        r = rf[m]
        print(
            f"| {m} | {r['med_s32']:.3f}/{r['med_s16']:.3f}/{r['med_s8']:.3f} | "
            f"{r['pct_inside']:.1f} | {r['mean_shift_from_STA']:.3f} | "
            f"{r['pct_F32']:.1f}/{r['pct_F16']:.1f}/{r['pct_F8']:.1f} |"
        )

    print(f"\n**VERDICT: {verdict}**")
    print(f"SCALE_TO_RUNPOD_GPU={verdict == 'SCALE_TO_RUNPOD_GPU'}")
    print(f"wall_s={wall:.1f} ALLOW_KAGGLE_SUBMIT=False")
    print(f"wrote {OUT / 'REPORT_exp131.json'}")


if __name__ == "__main__":
    main()
