#!/usr/bin/env python3
"""EXP113_TL_FINAL — zero-sum session-decomposed V1 twin on Fold-0 T3 R=1 & T2 s4."""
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
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp109_e2e_v1_twin.features import build_X_img, sta_masks_12
from siclink.exp110_sigmainv_twin.whiten import build_sigma_whiten
from siclink.exp111_fold0_standalone.ll import (
    build_A_session,
    build_A_unlabeled,
    exact_quad_ll,
    unit_test_quad_ll,
    within_cov,
)
from siclink.exp113_session_decomp.model import JointSessionDecompTwin
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

OUT = ROOT / "runs/exp113_session_decomp"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp113_session_decomp"
CACHE.mkdir(parents=True, exist_ok=True)
CACHE112 = ROOT / ".cache_tmp/exp112_aligned9u_twin"
MICE = ("mice1", "mice2")
T9 = 9
S_TR = 3
BATCH = 128
MAX_EPOCHS = 60
TAU_T3 = 0.20
TAU_T2 = 0.17
SHIPPED_T3 = {"mice1": 24.380, "mice2": 20.659, "mean": 22.520}
SHIPPED_T2 = {"mice1": 46.437, "mice2": 31.526, "mean": 38.982}
EXP112_T3 = 19.96
EXP112_T2 = 33.33
EXP112B_POOL = {"mice1": {"R100": 52.3, "hybrid_S": 25.706}, "mice2": {"R100": 44.7, "hybrid_S": 23.753}}
# EXP112B Check2 Base_KRR_9U_rel mean hybrid ~24.73; R100 52.3/44.7
EXP70_SESS = {
    "mice1": {0: 23.78, 1: 27.15, 2: 22.21},
    "mice2": {0: 20.72, 1: 20.19, 2: 21.07},
}
EXP112_SESS = {
    "mice1": {0: 20.97, 1: 23.88, 2: 18.46},
    "mice2": {0: 19.19, 1: 18.33, 2: 18.94},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e113] {msg}", flush=True)


def print_snip(path: Path, start_pat: str, n: int, tag: str) -> None:
    lines = path.read_text().splitlines()
    i = next(j for j, l in enumerate(lines) if start_pat in l)
    print(f"--- {tag} {path.name}:{i+1} ---", flush=True)
    for k, l in enumerate(lines[i : i + n], i + 1):
        print(f"{k:4d}| {l}", flush=True)


def flat_UT(Y):
    return Y.reshape(*Y.shape[:-2], -1)


def wflat(Y, sw):
    return flat_UT(Y) * sw.reshape(1, 1, -1)


def topk(L, yloc=None):
    if yloc is None:
        yloc = np.arange(L.shape[0])
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
        "R100_pct": float((order[:, :100] == yloc[:, None]).any(1).mean() * 100),
    }


def decode_fixed(L, ids, util, S, tau):
    """Untouched standard decoder: posterior(L, tau) @ util.T — NO global_norm, NO τ tune."""
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred_loc = (P @ util.T).argmax(1)
    pred_ids = ids[pred_loc]
    yloc = np.arange(len(L))
    pre = topk(L, yloc)
    return dict(
        **pre,
        Top1_post_pct=float((pred_loc == yloc).mean() * 100),
        unique_preds=int(len(np.unique(pred_ids))),
        hybrid_S=float(S[pred_ids, ids].mean()),
        pred=pred_ids,
        Ln=L,  # raw for diagnostics
    )


def build_W_session(cov_s, mean_cov):
    """W = Σ^{-1/2} with Σ = 0.5 cov_s + 0.5 mean_cov + exp50-ish shrink."""
    cov = 0.5 * cov_s + 0.5 * mean_cov
    diag = np.diag(cov).copy()
    reg = max(0.025, 0.2 * float(np.median(diag)))
    Sigma = 0.55 * cov + 0.45 * np.diag(np.maximum(diag, 0.1)) + reg * np.eye(len(cov))
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.maximum(evals, 1e-6)
    cond = float(evals.max() / evals.min())
    W = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    return W.astype(np.float64), cond, Sigma


def loss_terms(mu, y_mean, y_r1, W, log_scale):
    B = mu.shape[0]
    D = mu.shape[1] * mu.shape[2]
    muf = mu.reshape(B, D)
    ym = y_mean.reshape(B, D)
    yr = y_r1.reshape(B, D)
    mu_w, ym_w, yr_w = muf @ W, ym @ W, yr @ W
    L_wmse = ((mu_w - ym_w) ** 2).mean()
    L_mat = yr_w @ mu_w.T - 0.5 * (mu_w**2).sum(1, keepdim=True).T
    scale = log_scale.exp().clamp(0.02, 2.0)
    L_gence = F.cross_entropy(L_mat * scale, torch.arange(B, device=mu.device))
    return L_wmse + 0.05 * L_gence


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if k not in ("L", "Ln", "pred", "state", "P")}
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, list):
        return [clean(x) for x in o]
    return o


def exact_png(pred, gt, pix, memo):
    sc = np.asarray(eval_ocf_closed_bank(pred, gt, pix, memo, n_workers=1), np.float64)
    return float(sc.mean()), sc


def main():
    t_all = time.time()
    report = dict(experiment="EXP113_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False)

    print("=== PRE-RUN CODE PRINT (<=40 lines) ===", flush=True)
    print_snip(ROOT / "siclink/exp113_session_decomp/model.py", "def forward(self, F_core", 22, "(a) SessionDecomp forward")
    print_snip(Path(__file__), "loss_m = 0.5 * L_shared", 8, "(b) joint batch loss")
    print_snip(Path(__file__), "def build_W_session", 10, "(c) Σ_pool / Σ_s W")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")

    # Gates: disjoint
    patch_validation_folds()
    ids = load_fold_ids(0).seen.astype(np.int64)
    assert len(ids) == 2408
    tr_sessions = [0, 1, 2]
    tr_reps = [0, 1, 2]
    assert tr_sessions == [0, 1, 2] and 3 not in tr_sessions
    assert tr_reps == [0, 1, 2] and 3 not in tr_reps
    log(f"disjoint PASS |ids|={len(ids)}")

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp = ((img[ids] >= 128) * 1.0).astype(np.float32)
    pix = ((img >= 128) * 255).astype(np.uint8)

    ker = {
        k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k]
        for k in ("K_tt", "K_ct", "K_inv", "lam")
    }
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]

    # Memo seed
    memo_path = CACHE / "exact_pair_ocf_memo_exp113.npz"
    memo = ExactPairOCFMemo(memo_path)
    for src in (
        CACHE112 / "exact_pair_ocf_memo_exp112.npz",
        ROOT / "runs/exp50_reliable_time/pairs.npz",
    ):
        if src.exists():
            added = memo.seed_from_neighbors(src, n_glyphs=len(pix))
            log(f"memo seed {src.name}: +{added} size={len(memo)}")
    for d in range(len(pix)):
        memo.set(d, d, 100.0)
    memo.save()
    log(f"memo_seed_size={len(memo)}")

    # Unit test quad
    rng = np.random.default_rng(0)
    Q = rng.normal(size=(64, 32))
    T = rng.normal(size=(64, 32))
    A = np.eye(32) + 0.1 * rng.normal(size=(32, 32))
    A = 0.5 * (A + A.T) + np.eye(32)
    max_err = unit_test_quad_ll(Q, T, np.linalg.inv(A))
    assert max_err < 1e-5, max_err
    log(f"quad_ll_err={max_err:.2e} PASS")

    # X_img
    x_cache = ROOT / ".cache_tmp/exp109_e2e_v1_twin/X_img_f0.npz"
    X = np.load(x_cache)["X"] if x_cache.exists() else build_X_img(crisp, np.arange(2408))

    # Load EXP112 Y9 banks
    y9_path = CACHE112 / "Y9_banks_f0.npz"
    if not y9_path.exists():
        raise FileNotFoundError(y9_path)
    z9 = np.load(y9_path)
    banks9 = {
        m: dict(
            Y9_sess=[z9[f"{m}_s{s}"] for s in range(4)],
            sqrt_w=z9[f"{m}_sqrt_w"].astype(np.float64),
            U=int(z9[f"{m}_U"]),
            D=int(z9[f"{m}_D"]),
        )
        for m in MICE
    }
    D9 = {m: banks9[m]["D"] for m in MICE}
    log(f"Y9 D={D9}")

    def emp_krr(Y_emp):
        return signed_templates(Y_emp, ker)[0].astype(np.float64)

    # ═══════════════ STEP 0 Same-session headroom ═══════════════
    print("\n=== STEP0 Base_KRR_9U Pooled vs SameSess vs 50/50 (τ=0.20) ===", flush=True)
    t0 = time.time()
    step0 = {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        stack = np.concatenate([banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions], 1)
        emp_pool = flat_UT(stack.mean(1)) * sw
        T_pool = emp_krr(emp_pool)
        covs = [
            within_cov(wflat(banks9[m]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1))
            for s in tr_sessions
        ]
        mean_cov = np.mean(covs, 0)
        packs = {"pooled": [], "same_sess": [], "50_50": []}
        for si, s in enumerate(tr_sessions):
            Q = flat_UT(banks9[m]["Y9_sess"][s][:, 3]) * sw
            A = build_A_session(covs[si], mean_cov)
            emp_s = flat_UT(banks9[m]["Y9_sess"][s][:, tr_reps].mean(1)) * sw
            T_s = emp_krr(emp_s)
            T_mix = 0.5 * T_s + 0.5 * T_pool
            for tag, Tmpl in (("pooled", T_pool), ("same_sess", T_s), ("50_50", T_mix)):
                L = exact_quad_ll(Q, Tmpl, A)
                packs[tag].append(decode_fixed(L, ids, util, S, TAU_T3))
        step0[m] = {}
        for tag in packs:
            agg = {
                k: float(np.mean([p[k] for p in packs[tag]]))
                for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S")
            }
            agg["mean_sess_uniq"] = float(np.mean([p["unique_preds"] for p in packs[tag]]))
            step0[m][tag] = agg
            log(
                f"{m} {tag:10s} preT1={agg['Top1_pct']:.1f} R20={agg['R20_pct']:.1f} "
                f"R100={agg['R100_pct']:.1f} postT1={agg['Top1_post_pct']:.1f} "
                f"uniq={agg['mean_sess_uniq']:.0f} hS={agg['hybrid_S']:.3f}"
            )
        # Parity vs EXP112B pooled (τ=0.20)
        assert abs(step0[m]["pooled"]["R100_pct"] - EXP112B_POOL[m]["R100"]) < 0.5, (
            m,
            step0[m]["pooled"]["R100_pct"],
        )
        # hybrid ~24.73 mean; per-mouse from EXP112B Check2
        assert abs(step0[m]["pooled"]["hybrid_S"] - EXP112B_POOL[m]["hybrid_S"]) < 0.15, (
            m,
            step0[m]["pooled"]["hybrid_S"],
        )
        assert step0[m]["pooled"]["Top1_pct"] < 15.0
    mean_pool_h = 0.5 * (step0["mice1"]["pooled"]["hybrid_S"] + step0["mice2"]["pooled"]["hybrid_S"])
    assert abs(mean_pool_h - 24.73) < 0.1, mean_pool_h
    log(f"Base_KRR_9U_pooled parity PASS mean_hS={mean_pool_h:.3f} wall={time.time()-t0:.1f}s")
    report["step0"] = step0
    report["step0_wall"] = time.time() - t0

    # Print step0 table
    print(
        f"{'arm':16s} | {'m1 T1/R20/R100/post/uniq/hS':40s} | {'m2 ...':40s}",
        flush=True,
    )
    for tag in ("pooled", "same_sess", "50_50"):
        def fmt(m):
            r = step0[m][tag]
            return (
                f"{r['Top1_pct']:4.1f}/{r['R20_pct']:5.1f}/{r['R100_pct']:5.1f}/"
                f"{r['Top1_post_pct']:4.1f}/{r['mean_sess_uniq']:4.0f}/{r['hybrid_S']:5.2f}"
            )
        print(f"{tag:16s} | {fmt('mice1'):40s} | {fmt('mice2'):40s}", flush=True)

    # ═══════════════ Model + math gates ═══════════════
    model0 = JointSessionDecompTwin(134, 78, S_tr=S_TR, T=T9)
    assert not any(isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)) for mod in model0.modules())
    n_params = model0.n_params()
    log(f"n_params={n_params} zero_BN PASS")

    # Zero-sum + T2 session-agnostic gates
    model0 = model0.to(device)
    model0.eval()
    xb = torch.from_numpy(X[:32]).to(device)
    with torch.no_grad():
        (mu1, d1, f1), (mu2, d2, f2) = model0(xb)
        zs1 = float(d1.mean(0).abs().max().cpu())
        zs2 = float(d2.mean(0).abs().max().cpu())
        assert zs1 < 1e-5 and zs2 < 1e-5, (zs1, zs2)
        sh1a, sh2a = model0.predict_shared(xb)
        # zero delta weights — shared path must be bit-identical (eval mode, no Dropout noise)
        for ro in (model0.readout_m1, model0.readout_m2):
            ro.M_delta.zero_()
            ro.W_feat_delta.zero_()
            ro.W_time_delta.zero_()
            ro.b_delta.zero_()
        sh1b, sh2b = model0.predict_shared(xb)
        diff = float((sh1a - sh1b).abs().max().cpu() + (sh2a - sh2b).abs().max().cpu())
        assert diff == 0.0, diff
    log(f"zero_sum_delta_max={max(zs1,zs2):.2e} T2_zero_delta_bit_identical=PASS")

    # Cond Σ_s
    max_cond = 0.0
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        covs = [
            within_cov(wflat(banks9[m]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1))
            for s in tr_sessions
        ]
        mean_cov = np.mean(covs, 0)
        for c in covs:
            _, cond, _ = build_W_session(c, mean_cov)
            max_cond = max(max_cond, cond)
    assert max_cond < 500, max_cond
    log(f"max_cond(Σ_s)={max_cond:.1f} PASS")

    # ═══════════════ STAGE A ═══════════════
    print("\n=== STAGE A (s1,s3 reps{0,1} → hold s2) ===", flush=True)
    tA = time.time()
    stage_a_sessions = [0, 2]
    stage_a_hold = 1
    stage_a_reps = [0, 1]
    S_A = 2  # two train sessions in Stage A

    # Remap: Stage A uses sessions [0,2] as indices 0,1 in residual branch
    # We'll train with S_tr=2 for Stage A then S_tr=3 for Stage B
    # Simpler: always S_tr=3 but only supervise sessions present in stage;
    # for Stage A, only use s0 and s2 as residual slots 0 and 2, leave s1 unused in loss.

    Y_pool_A, Y_sess_A, Y_trials_pool_A, Y_trials_sess_A = {}, {}, {}, {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        U = banks9[m]["U"]
        chunks = [banks9[m]["Y9_sess"][s][:, stage_a_reps] for s in stage_a_sessions]
        stack = np.concatenate(chunks, 1)  # G,4,U,9
        Y_pool_A[m] = (stack.mean(1) * sw.reshape(U, 9)).astype(np.float32)
        Y_trials_pool_A[m] = (flat_UT(stack) * sw.reshape(1, 1, -1)).astype(np.float32)
        Y_sess_A[m] = []
        Y_trials_sess_A[m] = []
        for s in range(3):
            if s in stage_a_sessions:
                Ys = banks9[m]["Y9_sess"][s][:, stage_a_reps]
                Y_sess_A[m].append((Ys.mean(1) * sw.reshape(U, 9)).astype(np.float32))
                Y_trials_sess_A[m].append((flat_UT(Ys) * sw.reshape(1, 1, -1)).astype(np.float32))
            else:
                # placeholder (unused in Stage A loss for s1)
                Y_sess_A[m].append(Y_pool_A[m].copy())
                Y_trials_sess_A[m].append(Y_trials_pool_A[m][:, :2].copy())

    sta1 = sta_masks_12(X, Y_pool_A["mice1"], np.arange(2408))
    sta2 = sta_masks_12(X, Y_pool_A["mice2"], np.arange(2408))
    model = JointSessionDecompTwin(134, 78, S_tr=3, T=T9).to(device)
    model.init_sta(sta1, sta2)

    def prep_norm(Ym, fit):
        mu = Ym[fit].mean(0)
        sd = np.maximum(Ym[fit].std(0), 1e-3)
        return ((Ym - mu) / sd).astype(np.float32), mu, sd

    def train_loop(
        model,
        X,
        Y_pool,
        Y_trials_pool,
        Y_sess,
        Y_trials_sess,
        active_sessions,
        device,
        seed,
        epochs,
        monitor_fn=None,
        monitor_every=10,
    ):
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        fit = np.arange(2408)
        # normalize pooled
        Yp_n, mu_p, sd_p = {}, {}, {}
        Ytp_n = {}
        Ys_n, Yts_n = {}, {}
        Wn_pool, Wn_sess = {}, {}
        for m in MICE:
            Yp_n[m], mu_p[m], sd_p[m] = prep_norm(Y_pool[m], fit)
            muf, sdf = mu_p[m].reshape(-1), sd_p[m].reshape(-1)
            Ytp_n[m] = ((Y_trials_pool[m] - muf) / sdf).astype(np.float32)
            _, Wn_pool[m] = build_sigma_whiten(Ytp_n[m][fit])
            Ys_n[m], Yts_n[m] = [], []
            covs = []
            for s in range(3):
                Yn, mu_s, sd_s = prep_norm(Y_sess[m][s], fit)
                # use pooled mu/sd for consistency across shared+delta head
                Yn = ((Y_sess[m][s] - mu_p[m]) / sd_p[m]).astype(np.float32)
                Ytn = ((Y_trials_sess[m][s] - muf) / sdf).astype(np.float32)
                Ys_n[m].append(Yn)
                Yts_n[m].append(Ytn)
                covs.append(within_cov(Ytn[fit]))
            mean_cov = np.mean(covs, 0)
            Wn_sess[m] = []
            for s in range(3):
                W, cond, _ = build_W_session(covs[s], mean_cov)
                Wn_sess[m].append(W)

        Xt = torch.from_numpy(X).to(device)
        Ypt = {m: torch.from_numpy(Yp_n[m]).to(device) for m in MICE}
        Ytpt = {m: torch.from_numpy(Ytp_n[m]).to(device) for m in MICE}
        Yst = {m: [torch.from_numpy(Ys_n[m][s]).to(device) for s in range(3)] for m in MICE}
        Ytst = {m: [torch.from_numpy(Yts_n[m][s]).to(device) for s in range(3)] for m in MICE}
        Wt_p = {m: torch.from_numpy(Wn_pool[m]).float().to(device) for m in MICE}
        Wt_s = {m: [torch.from_numpy(Wn_sess[m][s]).float().to(device) for s in range(3)] for m in MICE}
        n_tr_p = {m: Y_trials_pool[m].shape[1] for m in MICE}
        n_tr_s = {m: [Y_trials_sess[m][s].shape[1] for s in range(3)] for m in MICE}
        U = {m: Y_pool[m].shape[1] for m in MICE}

        log_s = {m: nn.Parameter(torch.zeros((), device=device)) for m in MICE}
        groups = model.param_groups()
        groups.append({"params": list(log_s.values()), "lr": 2.5e-3, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_T3 = {m: {"ep": monitor_every, "score": -1e9, "state": None} for m in MICE}
        best_T2 = {m: {"ep": monitor_every, "score": -1e9, "state": None} for m in MICE}
        curve = []
        states_by_ep = {}

        for ep in range(1, epochs + 1):
            model.train()
            order = rng.permutation(2408)
            for i0 in range(0, len(order), BATCH):
                ix = order[i0 : i0 + BATCH]
                if len(ix) < 8:
                    continue
                xb = Xt[ix] + torch.randn_like(Xt[ix]) * 0.05
                outs = model(xb)  # ((mu,d,full)_m1, (mu,d,full)_m2)
                total = 0.0
                for mi, m in enumerate(MICE):
                    mu, delta_c, full = outs[mi]
                    # Term A: shared
                    t_any = torch.randint(0, n_tr_p[m], (len(ix),), device=device)
                    y_r1 = Ytpt[m][ix, t_any].reshape(len(ix), U[m], T9)
                    L_shared = loss_terms(mu, Ypt[m][ix], y_r1, Wt_p[m], log_s[m])
                    # Term B: full per active session
                    L_full_parts = []
                    for s in active_sessions:
                        t_s = torch.randint(0, n_tr_s[m][s], (len(ix),), device=device)
                        y_r1_s = Ytst[m][s][ix, t_s].reshape(len(ix), U[m], T9)
                        L_full_parts.append(
                            loss_terms(full[s], Yst[m][s][ix], y_r1_s, Wt_s[m][s], log_s[m])
                        )
                    L_full = torch.stack(L_full_parts).mean()
                    # loss_m = 0.5 * L_shared + 0.5 * L_full + regs
                    ro = model.readout_m1 if m == "mice1" else model.readout_m2
                    loss_m = 0.5 * L_shared + 0.5 * L_full + ro.reg_M_shared() + ro.reg_M_delta()
                    total = total + loss_m
                opt.zero_grad()
                total.backward()
                opt.step()
            sched.step()

            if monitor_fn and (ep % monitor_every == 0 or ep == epochs):
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                states_by_ep[ep] = state
                stats = dict(mu_p=mu_p, sd_p=sd_p)
                metrics = monitor_fn(model, stats)
                curve.append(dict(ep=ep, **metrics))
                log(
                    f"  ep{ep}/{epochs} T3sh={metrics['T3_shared_m1']:.1f}/{metrics['T3_shared_m2']:.1f} "
                    f"T3full={metrics['T3_full_m1']:.1f}/{metrics['T3_full_m2']:.1f} "
                    f"T2sh={metrics['T2_shared_m1']:.1f}/{metrics['T2_shared_m2']:.1f}"
                )
                for m, k3, k2 in (
                    ("mice1", "T3_full_m1", "T2_shared_m1"),
                    ("mice2", "T3_full_m2", "T2_shared_m2"),
                ):
                    if metrics[k3] > best_T3[m]["score"]:
                        best_T3[m] = dict(ep=ep, score=metrics[k3], state=copy.deepcopy(state))
                    if metrics[k2] > best_T2[m]["score"]:
                        best_T2[m] = dict(ep=ep, score=metrics[k2], state=copy.deepcopy(state))

        return best_T3, best_T2, curve, dict(mu_p=mu_p, sd_p=sd_p), states_by_ep

    @torch.no_grad()
    def predict_templates(model, X, mu_p, sd_p, device):
        """Returns shared (G,U,T) and full list[S](G,U,T) in original weighted space."""
        model.eval()
        Xt = torch.from_numpy(X).to(device)
        sh, fulls = {m: [] for m in MICE}, {m: [[] for _ in range(3)] for m in MICE}
        for i0 in range(0, len(X), 128):
            xb = Xt[i0 : i0 + 128]
            outs = model(xb)
            for mi, m in enumerate(MICE):
                mu, _, full = outs[mi]
                sh[m].append(mu.cpu().numpy())
                for s in range(3):
                    fulls[m][s].append(full[s].cpu().numpy())
        out_sh, out_full = {}, {}
        for m in MICE:
            # denorm: pred_n * sd + mu
            sn = np.concatenate(sh[m])
            out_sh[m] = (sn * sd_p[m] + mu_p[m]).astype(np.float32)
            out_full[m] = []
            for s in range(3):
                fn = np.concatenate(fulls[m][s])
                out_full[m].append((fn * sd_p[m] + mu_p[m]).astype(np.float32))
        return out_sh, out_full

    def monitor_A(model, stats):
        sh, full = predict_templates(model, X, stats["mu_p"], stats["sd_p"], device)
        out = {}
        for m in MICE:
            sw = banks9[m]["sqrt_w"]
            T_sh = flat_UT(sh[m])
            covs_inner = [
                within_cov(
                    wflat(banks9[m]["Y9_sess"][s][:, stage_a_reps], sw).reshape(2408, 2, -1)
                )
                for s in stage_a_sessions
            ]
            mean_cov = np.mean(covs_inner, 0)
            r20_sh, r20_full = [], []
            for si, s in enumerate(stage_a_sessions):
                Q = flat_UT(banks9[m]["Y9_sess"][s][:, 2]) * sw
                A = build_A_session(covs_inner[si], mean_cov)
                r20_sh.append(topk(exact_quad_ll(Q, T_sh, A))["R20_pct"])
                T_f = flat_UT(full[m][s])
                r20_full.append(topk(exact_quad_ll(Q, T_f, A))["R20_pct"])
            tag = "m1" if m == "mice1" else "m2"
            out[f"T3_shared_{tag}"] = float(np.mean(r20_sh))
            out[f"T3_full_{tag}"] = float(np.mean(r20_full))
            # T2 shared on held-out s2
            Q2 = flat_UT(banks9[m]["Y9_sess"][stage_a_hold].mean(1)) * sw
            A2 = build_A_unlabeled(wflat(banks9[m]["Y9_sess"][stage_a_hold], sw).reshape(2408, 4, -1))
            out[f"T2_shared_{tag}"] = topk(exact_quad_ll(Q2, T_sh, A2))["R20_pct"]
        return out

    best_T3_A, best_T2_A, curve_A, stats_A, _ = train_loop(
        model,
        X,
        Y_pool_A,
        Y_trials_pool_A,
        Y_sess_A,
        Y_trials_sess_A,
        active_sessions=stage_a_sessions,
        device=device,
        seed=113,
        epochs=MAX_EPOCHS,
        monitor_fn=monitor_A,
        monitor_every=10,
    )

    # Row-perm gate
    model.load_state_dict(best_T3_A["mice1"]["state"])
    sh, full = predict_templates(model, X, stats_A["mu_p"], stats_A["sd_p"], device)
    sw = banks9["mice1"]["sqrt_w"]
    Q = flat_UT(banks9["mice1"]["Y9_sess"][0][:, 2]) * sw
    cov0 = within_cov(wflat(banks9["mice1"]["Y9_sess"][0][:, stage_a_reps], sw).reshape(2408, 2, -1))
    A = build_A_session(cov0, cov0)
    L0 = exact_quad_ll(Q, flat_UT(full["mice1"][0]), A)
    perm = np.random.default_rng(0).permutation(2408)
    L_p = exact_quad_ll(Q[perm], flat_UT(full["mice1"][0]), A)
    # row-perm of raw L (no norm): L_p[i] should equal L0[perm[i]]
    row_diff = float(np.max(np.abs(L_p - L0[perm])))
    assert row_diff < 1e-4, row_diff
    log(f"row_perm_max_diff={row_diff:.2e} PASS")

    # Health: rms delta / rms shared
    model.load_state_dict(best_T3_A["mice1"]["state"])
    st = model.state_dict()
    for k, v in best_T3_A["mice2"]["state"].items():
        if k.startswith("readout_m2"):
            st[k] = v
    model.load_state_dict(st)
    with torch.no_grad():
        xb = torch.from_numpy(X[:256]).to(device)
        (mu1, d1, _), (mu2, d2, _) = model(xb)
        rms_ratio = {
            "mice1": float((d1.pow(2).mean().sqrt() / (mu1.pow(2).mean().sqrt() + 1e-8)).cpu()),
            "mice2": float((d2.pow(2).mean().sqrt() / (mu2.pow(2).mean().sqrt() + 1e-8)).cpu()),
        }
        cos_rf = {}
        for m, ro in (("mice1", model.readout_m1), ("mice2", model.readout_m2)):
            Ms = ro.M_hat_shared()
            Mh = ro.M_hat_sessions()
            # mean cos over sessions, units
            flat_s = Ms.flatten(1)
            cos_list = []
            for s in range(3):
                flat_h = Mh[s].flatten(1)
                cos_list.append(
                    F.cosine_similarity(flat_s, flat_h, dim=1).mean().item()
                )
            cos_rf[m] = float(np.mean(cos_list))
    log(f"rms(Δ)/rms(μ)={rms_ratio} mean_cos(M_s,M_sh)={cos_rf}")

    ep_T3 = {m: best_T3_A[m]["ep"] for m in MICE}
    ep_T2 = {m: best_T2_A[m]["ep"] for m in MICE}
    log(f"Stage A wall={time.time()-tA:.1f}s best_T3={ep_T3} best_T2={ep_T2}")
    report["stage_a"] = dict(
        curve=curve_A,
        best_epoch_T3=ep_T3,
        best_epoch_T2=ep_T2,
        rms_ratio=rms_ratio,
        mean_cos_rf=cos_rf,
        wall=time.time() - tA,
    )

    # ═══════════════ STAGE B ═══════════════
    print("\n=== STAGE B Fold-0 refit (seeds 113,114,115) ===", flush=True)
    tB = time.time()
    Y_pool_B, Y_sess_B, Y_trials_pool_B, Y_trials_sess_B = {}, {}, {}, {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        U = banks9[m]["U"]
        chunks = [banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions]
        stack = np.concatenate(chunks, 1)
        Y_pool_B[m] = (stack.mean(1) * sw.reshape(U, 9)).astype(np.float32)
        Y_trials_pool_B[m] = (flat_UT(stack) * sw.reshape(1, 1, -1)).astype(np.float32)
        Y_sess_B[m], Y_trials_sess_B[m] = [], []
        for s in tr_sessions:
            Ys = banks9[m]["Y9_sess"][s][:, tr_reps]
            Y_sess_B[m].append((Ys.mean(1) * sw.reshape(U, 9)).astype(np.float32))
            Y_trials_sess_B[m].append((flat_UT(Ys) * sw.reshape(1, 1, -1)).astype(np.float32))

    preds_T3_full = {m: [[] for _ in range(3)] for m in MICE}
    preds_T3_shared = {m: [] for m in MICE}
    preds_T2_shared = {m: [] for m in MICE}

    for seed in (113, 114, 115):
        log(f"Stage B seed={seed}")
        model_s = JointSessionDecompTwin(134, 78, S_tr=3, T=T9).to(device)
        model_s.init_sta(
            sta_masks_12(X, Y_pool_B["mice1"], np.arange(2408)),
            sta_masks_12(X, Y_pool_B["mice2"], np.arange(2408)),
        )
        max_ep = max(max(ep_T3.values()), max(ep_T2.values()))

        # custom train saving states at needed epochs
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        fit = np.arange(2408)
        Yp_n, mu_p, sd_p, Ytp_n, Ys_n, Yts_n, Wn_pool, Wn_sess = {}, {}, {}, {}, {}, {}, {}, {}
        for m in MICE:
            Yp_n[m], mu_p[m], sd_p[m] = prep_norm(Y_pool_B[m], fit)
            muf, sdf = mu_p[m].reshape(-1), sd_p[m].reshape(-1)
            Ytp_n[m] = ((Y_trials_pool_B[m] - muf) / sdf).astype(np.float32)
            _, Wn_pool[m] = build_sigma_whiten(Ytp_n[m])
            Ys_n[m], Yts_n[m], covs = [], [], []
            for s in range(3):
                Yn = ((Y_sess_B[m][s] - mu_p[m]) / sd_p[m]).astype(np.float32)
                Ytn = ((Y_trials_sess_B[m][s] - muf) / sdf).astype(np.float32)
                Ys_n[m].append(Yn)
                Yts_n[m].append(Ytn)
                covs.append(within_cov(Ytn))
            mean_cov = np.mean(covs, 0)
            Wn_sess[m] = [build_W_session(covs[s], mean_cov)[0] for s in range(3)]

        Xt = torch.from_numpy(X).to(device)
        Ypt = {m: torch.from_numpy(Yp_n[m]).to(device) for m in MICE}
        Ytpt = {m: torch.from_numpy(Ytp_n[m]).to(device) for m in MICE}
        Yst = {m: [torch.from_numpy(Ys_n[m][s]).to(device) for s in range(3)] for m in MICE}
        Ytst = {m: [torch.from_numpy(Yts_n[m][s]).to(device) for s in range(3)] for m in MICE}
        Wt_p = {m: torch.from_numpy(Wn_pool[m]).float().to(device) for m in MICE}
        Wt_s = {m: [torch.from_numpy(Wn_sess[m][s]).float().to(device) for s in range(3)] for m in MICE}
        U = {m: Y_pool_B[m].shape[1] for m in MICE}
        log_s = {m: nn.Parameter(torch.zeros((), device=device)) for m in MICE}
        groups = model_s.param_groups()
        groups.append({"params": list(log_s.values()), "lr": 2.5e-3, "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep)
        snap = {}
        needed = set(ep_T3.values()) | set(ep_T2.values())

        for ep in range(1, max_ep + 1):
            model_s.train()
            order = rng.permutation(2408)
            for i0 in range(0, 2408, BATCH):
                ix = order[i0 : i0 + BATCH]
                if len(ix) < 8:
                    continue
                xb = Xt[ix] + torch.randn_like(Xt[ix]) * 0.05
                outs = model_s(xb)
                total = 0.0
                for mi, m in enumerate(MICE):
                    mu, _, full = outs[mi]
                    t_any = torch.randint(0, 9, (len(ix),), device=device)
                    y_r1 = Ytpt[m][ix, t_any].reshape(len(ix), U[m], T9)
                    L_shared = loss_terms(mu, Ypt[m][ix], y_r1, Wt_p[m], log_s[m])
                    parts = []
                    for s in tr_sessions:
                        t_s = torch.randint(0, 3, (len(ix),), device=device)
                        y_r1_s = Ytst[m][s][ix, t_s].reshape(len(ix), U[m], T9)
                        parts.append(loss_terms(full[s], Yst[m][s][ix], y_r1_s, Wt_s[m][s], log_s[m]))
                    L_full = torch.stack(parts).mean()
                    ro = model_s.readout_m1 if m == "mice1" else model_s.readout_m2
                    # loss_m = 0.5 * L_shared + 0.5 * L_full + regs
                    loss_m = 0.5 * L_shared + 0.5 * L_full + ro.reg_M_shared() + ro.reg_M_delta()
                    total = total + loss_m
                opt.zero_grad()
                total.backward()
                opt.step()
            sched.step()
            if ep in needed:
                snap[ep] = {k: v.detach().cpu().clone() for k, v in model_s.state_dict().items()}
            if ep % 10 == 0 or ep == max_ep:
                log(f"  seed={seed} ep{ep}/{max_ep}")

        # Assemble T3 snapshot (per-mouse best T3 epoch)
        model_s.load_state_dict(snap[ep_T3["mice1"]])
        cur = model_s.state_dict()
        for k, v in snap[ep_T3["mice2"]].items():
            if k.startswith("readout_m2"):
                cur[k] = v
        model_s.load_state_dict(cur)
        sh, full = predict_templates(model_s, X, mu_p, sd_p, device)
        for m in MICE:
            preds_T3_shared[m].append(sh[m])
            for s in range(3):
                preds_T3_full[m][s].append(full[m][s])

        # Assemble T2 snapshot
        model_s.load_state_dict(snap[ep_T2["mice1"]])
        cur = model_s.state_dict()
        for k, v in snap[ep_T2["mice2"]].items():
            if k.startswith("readout_m2"):
                cur[k] = v
        model_s.load_state_dict(cur)
        sh2, _ = predict_templates(model_s, X, mu_p, sd_p, device)
        for m in MICE:
            preds_T2_shared[m].append(sh2[m])

    T3_shared = {m: flat_UT(np.mean(preds_T3_shared[m], 0)) for m in MICE}
    T3_full = {m: [flat_UT(np.mean(preds_T3_full[m][s], 0)) for s in range(3)] for m in MICE}
    T2_shared = {m: flat_UT(np.mean(preds_T2_shared[m], 0)) for m in MICE}
    np.savez_compressed(
        CACHE / "stage_b_templates.npz",
        **{f"T3_shared_{m}": T3_shared[m] for m in MICE},
        **{f"T2_shared_{m}": T2_shared[m] for m in MICE},
        **{f"T3_full_{m}_s{s}": T3_full[m][s] for m in MICE for s in range(3)},
        ep_T3_m1=ep_T3["mice1"],
        ep_T3_m2=ep_T3["mice2"],
        ep_T2_m1=ep_T2["mice1"],
        ep_T2_m2=ep_T2["mice2"],
    )
    log("saved stage_b_templates.npz")
    # Base 50/50 templates
    T_5050 = {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        stack = np.concatenate([banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions], 1)
        T_pool = emp_krr(flat_UT(stack.mean(1)) * sw)
        T_5050[m] = []
        for s in tr_sessions:
            T_s = emp_krr(flat_UT(banks9[m]["Y9_sess"][s][:, tr_reps].mean(1)) * sw)
            T_5050[m].append(0.5 * T_s + 0.5 * T_pool)

    log(f"Stage B wall={time.time()-tB:.1f}s")
    report["stage_b_wall"] = time.time() - tB

    # ═══════════════ OFFICIAL EVAL ═══════════════
    print("\n=== Official Fold-0 Standalone REAL Exact PNG (τ=0.20/0.17) ===", flush=True)
    tE = time.time()
    master = {"Task3_R1": {}, "Task2_s4": {}}
    per_session_png = {}

    def eval_T3_arm(name, T_per_sess, do_png):
        master["Task3_R1"][name] = {}
        per_session_png[name] = {}
        for m in MICE:
            sw = banks9[m]["sqrt_w"]
            covs = [
                within_cov(wflat(banks9[m]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1))
                for s in tr_sessions
            ]
            mean_cov = np.mean(covs, 0)
            packs, preds_all = [], []
            for si, s in enumerate(tr_sessions):
                Q = flat_UT(banks9[m]["Y9_sess"][s][:, 3]) * sw
                A = build_A_session(covs[si], mean_cov)
                Tmpl = T_per_sess[m][si] if isinstance(T_per_sess[m], list) else T_per_sess[m]
                L = exact_quad_ll(Q, Tmpl, A)
                assert L.shape == (2408, 2408)
                pack = decode_fixed(L, ids, util, S, TAU_T3)
                packs.append(pack)
                preds_all.append(pack["pred"])
                assert pack["Top1_pct"] < 15.0, (name, m, s, pack["Top1_pct"])
                if do_png:
                    png_s, _ = exact_png(pack["pred"], ids, pix, memo)
                    per_session_png[name][f"{m}_s{s}"] = png_s
            agg = {
                k: float(np.mean([p[k] for p in packs]))
                for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S")
            }
            agg["mean_sess_uniq"] = float(np.mean([p["unique_preds"] for p in packs]))
            assert agg["mean_sess_uniq"] >= 600
            if do_png:
                pred_cat = np.concatenate(preds_all)
                png_mean, _ = exact_png(pred_cat, np.concatenate([ids] * 3), pix, memo)
                agg["exact_PNG"] = png_mean
                assert abs(png_mean - agg["hybrid_S"]) > 0.5, (name, m, png_mean, agg["hybrid_S"])
            master["Task3_R1"][name][m] = agg
            log(
                f"T3 {name} {m}: {agg['Top1_pct']:.1f}/{agg['R20_pct']:.1f}/{agg['R100_pct']:.1f} "
                f"post={agg['Top1_post_pct']:.1f} uniq={agg['mean_sess_uniq']:.0f} hS={agg['hybrid_S']:.2f}"
                + (f" PNG={agg.get('exact_PNG', float('nan')):.2f}" if do_png else "")
            )

    def eval_T2_arm(name, T_sh, do_png):
        master["Task2_s4"][name] = {}
        for m in MICE:
            sw = banks9[m]["sqrt_w"]
            Q = flat_UT(banks9[m]["Y9_sess"][3].mean(1)) * sw
            A = build_A_unlabeled(wflat(banks9[m]["Y9_sess"][3], sw).reshape(2408, 4, -1))
            L = exact_quad_ll(Q, T_sh[m], A)
            pack = decode_fixed(L, ids, util, S, TAU_T2)
            agg = {k: pack[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique_preds")}
            agg["mean_sess_uniq"] = float(pack["unique_preds"])
            assert agg["mean_sess_uniq"] >= 600
            if do_png:
                png, _ = exact_png(pack["pred"], ids, pix, memo)
                agg["exact_PNG"] = png
                assert abs(png - agg["hybrid_S"]) > 0.5
            master["Task2_s4"][name][m] = agg
            log(
                f"T2 {name} {m}: {agg['Top1_pct']:.1f}/{agg['R20_pct']:.1f}/{agg['R100_pct']:.1f} "
                f"post={agg['Top1_post_pct']:.1f} uniq={agg['mean_sess_uniq']:.0f} hS={agg['hybrid_S']:.2f}"
                + (f" PNG={agg.get('exact_PNG', float('nan')):.2f}" if do_png else "")
            )

    # Arms
    eval_T3_arm("Base_KRR_9U_50_50", T_5050, do_png=True)
    eval_T3_arm("EXP113_shared_only", {m: [T3_shared[m]] * 3 for m in MICE}, do_png=False)
    eval_T3_arm("EXP113_full_STANDALONE", T3_full, do_png=True)
    eval_T2_arm("EXP113_shared_STANDALONE", T2_shared, do_png=True)

    # NegCtrl
    rng_neg = np.random.default_rng(113)
    neg_ix = np.sort(rng_neg.choice(2408, 500, replace=False))
    Tsh = T3_full["mice1"][0][rng_neg.permutation(2408)]
    sw = banks9["mice1"]["sqrt_w"]
    Qn = (flat_UT(banks9["mice1"]["Y9_sess"][0][:, 3]) * sw)[neg_ix]
    covs = [
        within_cov(wflat(banks9["mice1"]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1))
        for s in tr_sessions
    ]
    An = build_A_session(covs[0], np.mean(covs, 0))
    Ln = exact_quad_ll(Qn, Tsh, An)
    x = Ln - Ln.mean(1, keepdims=True)
    scale = max(float(np.median(x.std(1))) * TAU_T3, 1e-5)
    kernel = np.exp(np.clip((x - x.max(1, keepdims=True)) / scale, -60, 0))
    P = (kernel / kernel.sum(1, keepdims=True)).astype(np.float32)
    pred_ids = ids[(P @ util.T).argmax(1)]
    neg_png, _ = exact_png(pred_ids, ids[neg_ix], pix, memo)
    assert neg_png <= 14.5, neg_png
    log(f"NegCtrl_exact_PNG={neg_png:.2f} PASS")

    # Master table
    print(
        f"\n{'task':8s}|{'model':26s}|m1 pre/post|m2 pre/post|uniq|hybrid|REAL_PNG|Δ112|Δship",
        flush=True,
    )

    def print_row(task, name, shipped_mean, base112):
        m1 = master[task][name]["mice1"]
        m2 = master[task][name]["mice2"]
        h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
        png = None
        if "exact_PNG" in m1:
            png = 0.5 * (m1["exact_PNG"] + m2["exact_PNG"])
        uniq = 0.5 * (m1["mean_sess_uniq"] + m2["mean_sess_uniq"])
        print(
            f"{task:8s}|{name:26s}|"
            f"{m1['Top1_pct']:4.1f}/{m1['R20_pct']:4.1f}/{m1['R100_pct']:4.1f} {m1['Top1_post_pct']:4.1f}|"
            f"{m2['Top1_pct']:4.1f}/{m2['R20_pct']:4.1f}/{m2['R100_pct']:4.1f} {m2['Top1_post_pct']:4.1f}|"
            f"{uniq:5.0f}|{h:5.2f}|"
            + (
                f"{m1['exact_PNG']:5.2f}/{m2['exact_PNG']:5.2f}/{png:5.2f}|{png-base112:+5.2f}|{png-shipped_mean:+5.2f}"
                if png is not None
                else f"hybrid-only hS={h:.2f}"
            ),
            flush=True,
        )

    for name in ("Base_KRR_9U_50_50", "EXP113_shared_only", "EXP113_full_STANDALONE"):
        print_row("Task3_R1", name, SHIPPED_T3["mean"], EXP112_T3)
    print_row("Task2_s4", "EXP113_shared_STANDALONE", SHIPPED_T2["mean"], EXP112_T2)

    print("\n-- Per-session Task3 REAL Exact PNG --", flush=True)
    for name in ("Base_KRR_9U_50_50", "EXP113_full_STANDALONE"):
        for m in MICE:
            for s in tr_sessions:
                png = per_session_png[name][f"{m}_s{s}"]
                print(
                    f"{name:26s} {m}_s{s}: PNG={png:.2f} vs112={EXP112_SESS[m][s]:.2f} "
                    f"vs70={EXP70_SESS[m][s]:.2f}",
                    flush=True,
                )

    # Verdict
    def png_mean(task, arm):
        return 0.5 * (
            master[task][arm]["mice1"]["exact_PNG"] + master[task][arm]["mice2"]["exact_PNG"]
        )

    exp113_t3 = png_mean("Task3_R1", "EXP113_full_STANDALONE")
    base5050_t3 = png_mean("Task3_R1", "Base_KRR_9U_50_50")
    exp113_t2 = png_mean("Task2_s4", "EXP113_shared_STANDALONE")
    beats_t3 = (exp113_t3 > EXP112_T3) and (exp113_t3 > base5050_t3)
    no_t2_regress = exp113_t2 >= (EXP112_T2 - 0.5)  # allow tiny noise; "without regressing"
    # Spec: without regressing Task 2 — strict: not worse than EXP112
    no_t2_regress = exp113_t2 >= EXP112_T2 - 1e-6
    verdict = "KEEP_AND_PROCEED_EXP114" if (beats_t3 and no_t2_regress) else "KILL"
    print(
        f"\nVERDICT = {verdict}\n"
        f"  T3 EXP113={exp113_t3:.3f} vs EXP112={EXP112_T3:.3f} vs 50/50={base5050_t3:.3f}\n"
        f"  T2 EXP113_shared={exp113_t2:.3f} vs EXP112={EXP112_T2:.3f}",
        flush=True,
    )

    report.update(
        dict(
            gates=dict(
                memo_seed_size=len(memo),
                Base_KRR_9U_pooled_parity=True,
                disjoint=True,
                zero_BN=True,
                max_cond_Sigma=max_cond,
                zero_sum_delta_max=max(zs1, zs2),
                T2_zero_delta_bit_identical=True,
                quad_ll_err=max_err,
                row_perm_max_diff=row_diff,
                NegCtrl_exact_PNG=neg_png,
                rms_ratio=rms_ratio,
                mean_cos_rf=cos_rf,
                best_epoch_T3=ep_T3,
                best_epoch_T2=ep_T2,
                n_params=n_params,
            ),
            master=master,
            per_session_png=per_session_png,
            stage_a_curve=curve_A,
            verdict=verdict,
            png_summary=dict(
                exp113_t3=exp113_t3,
                base5050_t3=base5050_t3,
                exp113_t2=exp113_t2,
                exp112_t3=EXP112_T3,
                exp112_t2=EXP112_T2,
            ),
            wall_total=time.time() - t_all,
            wall_eval=time.time() - tE,
            wall_step0=report["step0_wall"],
            wall_stage_a=report["stage_a"]["wall"],
            wall_stage_b=report["stage_b_wall"],
        )
    )
    memo.save()
    out = OUT / "REPORT_exp113_tl.json"
    out.write_text(json.dumps(clean(report), indent=2))
    print(f"\n=== STOP wall={report['wall_total']:.1f}s wrote {out} ALLOW_KAGGLE_SUBMIT=False ===", flush=True)


if __name__ == "__main__":
    main()
