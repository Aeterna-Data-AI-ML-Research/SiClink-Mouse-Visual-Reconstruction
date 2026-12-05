#!/usr/bin/env python3
"""EXP112_TL_FINAL — latency-aligned 9*U + w_tr reliability inside Σ⁻¹+GenCE twin."""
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
from siclink.exp110_sigmainv_twin.whiten import build_sigma_whiten
from siclink.exp111_fold0_standalone.ll import (
    build_A_session,
    build_A_unlabeled,
    exact_quad_ll,
    global_norm,
    unit_test_quad_ll,
    within_cov,
)
from siclink.exp112_aligned9u_twin.features import build_bank_Y9, s4_dead_sqrt_w
from siclink.exp112_aligned9u_twin.model import JointMultiMouseTwin9U
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

OUT = ROOT / "runs/exp112_aligned9u_twin"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / ".cache_tmp/exp112_aligned9u_twin"
CACHE.mkdir(parents=True, exist_ok=True)
MICE = ("mice1", "mice2")
N_WIN = len(WINDOWS)  # 6
T9 = 9
RANK = 6
TAU_GRID = (0.06, 0.09, 0.12, 0.16, 0.22, 0.30)
MAX_EPOCHS = 60
BATCH = 128
SHIPPED_T3 = {"mice1": 24.380, "mice2": 20.659, "mean": 22.520}
SHIPPED_T2 = {"mice1": 46.437, "mice2": 31.526, "mean": 38.982}
EXP70_SESS = {
    "mice1": {0: 23.78, 1: 27.15, 2: 22.21},
    "mice2": {0: 20.72, 1: 20.19, 2: 21.07},
}
EXP111_R100 = {"mice1": 49.4, "mice2": 42.2}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e112] {msg}", flush=True)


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
    return float(S[pred_ids, ids].mean()), pred_ids, pred_loc


def score_pack(Q, T, A, ids, util, S, tau):
    L = exact_quad_ll(Q, T, A)
    Ln, scale = global_norm(L)
    tk = topk(Ln)
    h, pred, ploc = hybrid(Ln, ids, util, S, tau)
    post_t1 = float((ploc == np.arange(len(ploc))).mean() * 100)
    return dict(
        **tk,
        Top1_post_pct=post_t1,
        hybrid_S=h,
        unique_preds=int(len(np.unique(pred))),
        med_row_std=float(np.median(L.std(1))),
        scale=scale,
        tau=tau,
        L=L,
        Ln=Ln,
        pred=pred,
    )


def flat_UT(Y_UT):
    return Y_UT.reshape(*Y_UT.shape[:-2], -1)


def extract_regs_6u(raw_days):
    out = []
    for raw in raw_days:
        p = raw.reshape(-1, *raw.shape[-2:]).mean(0)
        reg, _ = time_bank(raw, p)
        G, R, U = raw.shape[:3]
        out.append(reg.reshape(G, R, U, N_WIN).astype(np.float32))
    return out


def krr_templates(Y_emp, ker):
    return signed_templates(Y_emp, ker)[0].astype(np.float64)


def loss_genCE(yhat, y_mean, y_r1, W, log_scale, readout):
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


def train_genCE(model, X, Y_mean, Y_trials, fit_glyphs, device, seed, epochs, monitor_fn=None, monitor_every=10):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    U1 = Y_mean["mice1"].shape[1]
    U2 = Y_mean["mice2"].shape[1]
    T = Y_mean["mice1"].shape[2]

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
    Wn = {m: build_sigma_whiten(Ytn[m][fit_glyphs])[1] for m in MICE}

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
        for p, Ytr, W, ls, nt in (
            (p1, Ytt["mice1"], Wt["mice1"], log_s1, n_tr["mice1"]),
            (p2, Ytt["mice2"], Wt["mice2"], log_s2, n_tr["mice2"]),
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
            l1 = loss_genCE(p1, Y1t[ix], y_r1, Wt["mice1"], log_s1, model.readout_m1)
            l2 = loss_genCE(p2, Y2t[ix], y_r2, Wt["mice2"], log_s2, model.readout_m2)
            opt.zero_grad()
            (l1 + l2).backward()
            opt.step()
        sched.step()
        if monitor_fn and (ep % monitor_every == 0 or ep == epochs):
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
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
    return best, curve, dict(mu1=mu1, sd1=sd1, mu2=mu2, sd2=sd2)


def seed_memo(pix: np.ndarray) -> ExactPairOCFMemo:
    memo_path = CACHE / "exact_pair_ocf_memo_exp112.npz"
    memo = ExactPairOCFMemo(memo_path)
    n0 = len(memo)
    for src in (
        ROOT / "runs/exp50_reliable_time/pairs.npz",
        ROOT / "runs/exp73_evidence_ladder/t2_pairs0.npz",
        ROOT / ".cache_tmp/exact_pair_ocf_memo.npz",
    ):
        if src.exists():
            added = memo.seed_from_neighbors(src, n_glyphs=len(pix))
            log(f"memo seed {src.name}: +{added} (size={len(memo)})")
    for d in range(len(pix)):
        memo.set(d, d, 100.0)
    memo.save()
    log(f"memo_seed_size initial→final {n0}→{len(memo)}")
    return memo


def exact_png_mean(pred_ids, gt_ids, pix, memo, n_workers=4):
    sc = np.asarray(eval_ocf_closed_bank(pred_ids, gt_ids, pix, memo, n_workers=n_workers), np.float64)
    return float(sc.mean()), sc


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
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    t_all = time.time()
    report = dict(experiment="EXP112_TL_FINAL", ALLOW_KAGGLE_SUBMIT=False)

    # ── Mandatory pre-run code print ──
    print("=== PRE-RUN CODE PRINT (<=35 lines) ===", flush=True)
    print_snip(ROOT / "siclink/exp112_aligned9u_twin/features.py", "def build_bank_Y9", 18, "(a) 9*U builder+w_tr")
    print_snip(ROOT / "siclink/exp112_aligned9u_twin/features.py", "sqrt_w = np.clip", 6, "(a2) w_tr formula")
    print_snip(ROOT / "siclink/exp111_fold0_standalone/ll.py", "def exact_quad_ll", 12, "(b) exact_quad_ll+global_norm")
    print_snip(Path(__file__), "stage_a_sessions = [0, 2]", 8, "(c) Stage A s1,s3→s2")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    log(f"device={device}")

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    assert len(ids) == 2408
    tr_sessions = [0, 1, 2]
    tr_reps = [0, 1, 2]
    assert tr_sessions == [0, 1, 2] and 3 not in tr_sessions
    assert tr_reps == [0, 1, 2] and 3 not in tr_reps
    log(f"Fold-0 disjoint PASS |ids|={len(ids)} tr_sessions={tr_sessions} tr_reps={tr_reps}")

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    crisp = ((img[ids] >= 128) * 1.0).astype(np.float32)
    pix = ((img >= 128) * 255).astype(np.uint8)  # full bank for OCF memo

    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}
    ker = {
        k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k]
        for k in ("K_tt", "K_ct", "K_inv", "lam")
    }
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]

    # Seed warm memo
    memo = seed_memo(pix)
    report["memo_seed_size"] = len(memo)

    # ── Unit tests ──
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
    if x_cache.exists():
        X = np.load(x_cache)["X"]
    else:
        X = build_X_img(crisp, np.arange(2408))
        np.savez_compressed(x_cache, X=X)

    # ── Feature banks ──
    log("Building 6U regs + 9U latency-aligned banks…")
    regs6 = {m: extract_regs_6u(raw[m]) for m in MICE}
    D6 = {m: int(np.prod(regs6[m][0].shape[2:])) for m in MICE}

    banks9 = {}
    y9_cache = CACHE / "Y9_banks_f0.npz"
    if y9_cache.exists():
        z = np.load(y9_cache, allow_pickle=True)
        for m in MICE:
            banks9[m] = dict(
                Y9_sess=[z[f"{m}_s{s}"] for s in range(4)],
                sqrt_w=z[f"{m}_sqrt_w"],
                r_tr=z[f"{m}_r_tr"],
                U=int(z[f"{m}_U"]),
                D=int(z[f"{m}_D"]),
            )
        log(f"loaded Y9 cache D={ {m: banks9[m]['D'] for m in MICE} }")
    else:
        for m in MICE:
            banks9[m] = build_bank_Y9(raw[m], fit_sessions=tr_sessions, fit_reps=tr_reps)
            log(
                f"{m} Y9 D={banks9[m]['D']} U={banks9[m]['U']} "
                f"r_tr med={np.median(banks9[m]['r_tr']):.3f} "
                f"sqrt_w med={np.median(banks9[m]['sqrt_w']):.3f}"
            )
        np.savez_compressed(
            y9_cache,
            **{f"{m}_s{s}": banks9[m]["Y9_sess"][s] for m in MICE for s in range(4)},
            **{f"{m}_sqrt_w": banks9[m]["sqrt_w"] for m in MICE},
            **{f"{m}_r_tr": banks9[m]["r_tr"] for m in MICE},
            **{f"{m}_U": banks9[m]["U"] for m in MICE},
            **{f"{m}_D": banks9[m]["D"] for m in MICE},
        )

    D9 = {m: banks9[m]["D"] for m in MICE}
    assert D9["mice1"] == 134 * 9 == 1206
    assert D9["mice2"] == 78 * 9 == 702

    # Y9 mean parity gate
    y9_parity = {}
    for m in MICE:
        stack = np.concatenate([banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions], 1)  # G,9,U,9
        Y_trials = flat_UT(stack)  # G,9,D
        Y_mean = stack.mean(1)  # G,U,9
        assert np.allclose(Y_trials.mean(1), flat_UT(Y_mean), atol=1e-4)
        y9_parity[m] = True
    log(f"Y9_mean_parity PASS {y9_parity}")

    # Weighted banks
    def wflat(Y_GRUT, sw):
        return flat_UT(Y_GRUT) * sw.reshape(1, 1, -1)

    def wmean(Y_GUT, sw):
        return flat_UT(Y_GUT) * sw.reshape(1, -1)

    dead_sw = {m: s4_dead_sqrt_w(banks9[m]["Y9_sess"][3]) for m in MICE}

    # ── Zero BN + model smoke ──
    model0 = JointMultiMouseTwin9U(134, 78, T=T9, R=RANK)
    assert not any(isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)) for mod in model0.modules())
    n_params = model0.n_params()
    assert 300_000 <= n_params <= 400_000, n_params
    log(f"n_params={n_params} zero_BN PASS")

    # ═══════════════ STEP 0 Base_KRR gap decomposition ═══════════════
    print("\n=== STEP0 Base_KRR Gap Decomposition (τ_g=0.16 diagnostic) ===", flush=True)
    t0 = time.time()
    TAU_DIAG = 0.16
    step0 = {"Task3_R1": {}, "Task2_s4": {}}

    def eval_arm_T3(Q_fn, T_fn, A_fn, tag):
        rows = {}
        for m in MICE:
            packs = []
            for s in tr_sessions:
                Q = Q_fn(m, s)
                T = T_fn(m)
                A = A_fn(m, s)
                packs.append(score_pack(Q, T, A, ids, util, S, TAU_DIAG))
            agg = {
                k: float(np.mean([p[k] for p in packs]))
                for k in ("Top1_pct", "R20_pct", "R100_pct", "hybrid_S")
            }
            rows[m] = agg
        return rows

    def eval_arm_T2(Q_fn, T_fn, A_fn):
        rows = {}
        for m in MICE:
            pack = score_pack(Q_fn(m), T_fn(m), A_fn(m), ids, util, S, TAU_DIAG)
            rows[m] = {k: pack[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "hybrid_S")}
        return rows

    # Templates from legal train emp → KRR
    def emp_krr_6(m):
        stack = np.concatenate([regs6[m][s][:, tr_reps] for s in tr_sessions], 1)
        return krr_templates(flat_UT(stack.mean(1)), ker)

    def emp_krr_9(m, weighted=False):
        stack = np.concatenate([banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions], 1)
        emp = flat_UT(stack.mean(1))
        if weighted:
            emp = emp * banks9[m]["sqrt_w"]
        return krr_templates(emp, ker)

    # Cov helpers
    def A_sess_6(m, s):
        covs = [within_cov(flat_UT(regs6[m][ss][:, tr_reps]).reshape(2408, 3, -1)) for ss in tr_sessions]
        return build_A_session(covs[tr_sessions.index(s)], np.mean(covs, 0))

    def A_sess_9(m, s, weighted=False):
        sw = banks9[m]["sqrt_w"] if weighted else np.ones(D9[m])
        covs = [
            within_cov(wflat(banks9[m]["Y9_sess"][ss][:, tr_reps], sw).reshape(2408, 3, -1))
            for ss in tr_sessions
        ]
        return build_A_session(covs[tr_sessions.index(s)], np.mean(covs, 0))

    def A_s4_6(m):
        return build_A_unlabeled(flat_UT(regs6[m][3]).reshape(2408, 4, -1))

    def A_s4_9(m, weighted=False, dead=False):
        sw = banks9[m]["sqrt_w"].copy() if weighted else np.ones(D9[m])
        if dead:
            sw = sw * dead_sw[m]
        Y = wflat(banks9[m]["Y9_sess"][3], sw)
        return build_A_unlabeled(Y.reshape(2408, 4, -1))

    # Arm defs
    T6 = {m: emp_krr_6(m) for m in MICE}
    T9u = {m: emp_krr_9(m, weighted=False) for m in MICE}
    T9r = {m: emp_krr_9(m, weighted=True) for m in MICE}

    step0["Task3_R1"]["Base_KRR_6U"] = eval_arm_T3(
        lambda m, s: flat_UT(regs6[m][s][:, 3]),
        lambda m: T6[m],
        A_sess_6,
        "6U",
    )
    step0["Task3_R1"]["Base_KRR_9U"] = eval_arm_T3(
        lambda m, s: flat_UT(banks9[m]["Y9_sess"][s][:, 3]),
        lambda m: T9u[m],
        lambda m, s: A_sess_9(m, s, False),
        "9U",
    )
    step0["Task3_R1"]["Base_KRR_9U_rel"] = eval_arm_T3(
        lambda m, s: flat_UT(banks9[m]["Y9_sess"][s][:, 3]) * banks9[m]["sqrt_w"],
        lambda m: T9r[m],
        lambda m, s: A_sess_9(m, s, True),
        "9U_rel",
    )

    step0["Task2_s4"]["Base_KRR_6U"] = eval_arm_T2(
        lambda m: flat_UT(regs6[m][3].mean(1)),
        lambda m: T6[m],
        A_s4_6,
    )
    step0["Task2_s4"]["Base_KRR_9U"] = eval_arm_T2(
        lambda m: flat_UT(banks9[m]["Y9_sess"][3].mean(1)),
        lambda m: T9u[m],
        lambda m: A_s4_9(m, False, False),
    )
    step0["Task2_s4"]["Base_KRR_9U_rel"] = eval_arm_T2(
        lambda m: flat_UT(banks9[m]["Y9_sess"][3].mean(1)) * banks9[m]["sqrt_w"],
        lambda m: T9r[m],
        lambda m: A_s4_9(m, True, False),
    )
    step0["Task2_s4"]["Base_KRR_9U_rel_dead025"] = eval_arm_T2(
        lambda m: flat_UT(banks9[m]["Y9_sess"][3].mean(1)) * banks9[m]["sqrt_w"] * dead_sw[m],
        lambda m: T9r[m],  # dead_p is inference-only on s4 queries / Σ
        lambda m: A_s4_9(m, True, True),
    )

    print(
        f"{'arm':28s} | {'T3 Top1/R20/R100/hS':28s} | {'T2 Top1/R20/R100/hS':28s}",
        flush=True,
    )
    for arm in ("Base_KRR_6U", "Base_KRR_9U", "Base_KRR_9U_rel"):
        t3m = step0["Task3_R1"][arm]
        t2m = step0["Task2_s4"][arm]
        def fmt(rows):
            m1, m2 = rows["mice1"], rows["mice2"]
            return (
                f"{0.5*(m1['Top1_pct']+m2['Top1_pct']):4.1f}/"
                f"{0.5*(m1['R20_pct']+m2['R20_pct']):5.1f}/"
                f"{0.5*(m1['R100_pct']+m2['R100_pct']):5.1f}/"
                f"{0.5*(m1['hybrid_S']+m2['hybrid_S']):5.2f}"
            )
        print(f"{arm:28s} | {fmt(t3m):28s} | {fmt(t2m):28s}", flush=True)
    arm = "Base_KRR_9U_rel_dead025"
    t2m = step0["Task2_s4"][arm]
    print(f"{arm:28s} | {'(T3 N/A)':28s} | {fmt(t2m):28s}", flush=True)
    log(f"Step0 wall={time.time()-t0:.1f}s")

    report["step0"] = step0
    report["step0_wall"] = time.time() - t0

    # ═══════════════ STAGE A: s1,s3 → inner s2 ═══════════════
    stage_a_sessions = [0, 2]  # s1, s3
    stage_a_hold_t2 = 1  # s2
    stage_a_reps = [0, 1]
    print("\n=== STAGE A Inner Lock (s1,s3 reps{0,1} → hold s2) ===", flush=True)
    tA = time.time()

    Y_mean_A, Y_trials_A = {}, {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        chunks = [banks9[m]["Y9_sess"][s][:, stage_a_reps] for s in stage_a_sessions]
        stack = np.concatenate(chunks, 1)  # G,4,U,9
        # reliability-weighted targets
        Y_mean_A[m] = (stack.mean(1) * sw.reshape(banks9[m]["U"], 9)).astype(np.float32)
        Y_trials_A[m] = (flat_UT(stack) * sw.reshape(1, 1, -1)).astype(np.float32)
        assert np.allclose(Y_trials_A[m].mean(1), flat_UT(Y_mean_A[m]), atol=1e-4)

    sta1 = sta_masks_12(X, Y_mean_A["mice1"], np.arange(2408))
    sta2 = sta_masks_12(X, Y_mean_A["mice2"], np.arange(2408))
    model = JointMultiMouseTwin9U(
        Y_mean_A["mice1"].shape[1], Y_mean_A["mice2"].shape[1], T=T9, R=RANK
    ).to(device)
    model.init_sta(sta1, sta2)

    def session_covs9(m, sessions, reps, weighted=True):
        sw = banks9[m]["sqrt_w"] if weighted else np.ones(D9[m])
        return [
            within_cov(wflat(banks9[m]["Y9_sess"][s][:, reps], sw).reshape(2408, len(reps), -1))
            for s in sessions
        ]

    def monitor_A(model, stats):
        P1, P2 = predict_all(model, X, stats["mu1"], stats["sd1"], stats["mu2"], stats["sd2"], device)
        out = {}
        for m, Pred in (("mice1", P1), ("mice2", P2)):
            Tmpl = flat_UT(Pred)  # already in weighted space (trained on weighted)
            sw = banks9[m]["sqrt_w"]
            # inner T3 R1: s1,s3 rep 2
            covs = session_covs9(m, stage_a_sessions, stage_a_reps, True)
            mean_cov = np.mean(covs, 0)
            r20s = []
            for si, s in enumerate(stage_a_sessions):
                Q = flat_UT(banks9[m]["Y9_sess"][s][:, 2]) * sw
                A = build_A_session(covs[si], mean_cov)
                Ln, _ = global_norm(exact_quad_ll(Q, Tmpl, A))
                r20s.append(topk(Ln)["R20_pct"])
            out[f"T3_R20_{'m1' if m=='mice1' else 'm2'}"] = float(np.mean(r20s))
            # inner T2: held-out healthy s2, 4 reps, unlabeled Σ
            Q2 = flat_UT(banks9[m]["Y9_sess"][stage_a_hold_t2].mean(1)) * sw
            A2 = build_A_unlabeled(
                wflat(banks9[m]["Y9_sess"][stage_a_hold_t2], sw).reshape(2408, 4, -1)
            )
            Ln2, _ = global_norm(exact_quad_ll(Q2, Tmpl, A2))
            out[f"T2_R20_{'m1' if m=='mice1' else 'm2'}"] = topk(Ln2)["R20_pct"]
        return out

    best_A, curve_A, stats_A = train_genCE(
        model, X, Y_mean_A, Y_trials_A, np.arange(2408), device, seed=112, epochs=MAX_EPOCHS,
        monitor_fn=monitor_A, monitor_every=10,
    )
    # Dual-snapshot
    model.load_state_dict(best_A["mice1"]["state"])
    st = model.state_dict()
    for k, v in best_A["mice2"]["state"].items():
        if k.startswith("readout_m2"):
            st[k] = v
    model.load_state_dict(st)
    P1A, P2A = predict_all(model, X, stats_A["mu1"], stats_A["sd1"], stats_A["mu2"], stats_A["sd2"], device)

    # Row-perm gate
    m = "mice1"
    sw = banks9[m]["sqrt_w"]
    Tmpl = flat_UT(P1A)
    Q = flat_UT(banks9[m]["Y9_sess"][0][:, 2]) * sw
    covs = session_covs9(m, [0, 2], [0, 1], True)
    A = build_A_session(covs[0], np.mean(covs, 0))
    L0 = exact_quad_ll(Q, Tmpl, A)
    Ln0, _ = global_norm(L0)
    # freeze scale: apply same center/scale to permuted
    perm = np.random.default_rng(0).permutation(2408)
    L_p = exact_quad_ll(Q[perm], Tmpl, A)
    # global_norm recomputes scale — for invariance of ranking after independent norm:
    Ln_p, _ = global_norm(L_p)
    row_diff = float(np.max(np.abs(Ln_p - Ln0[perm])))
    assert row_diff < 1e-4, row_diff
    log(f"row_perm_max_diff={row_diff:.2e} PASS")

    # Fast warm-memo τ_g* lock on 300 inner queries
    log("Locking τ_g* via warm-memo PNG (300 queries)…")
    rng_tau = np.random.default_rng(112)
    q_ix = np.sort(rng_tau.choice(2408, size=300, replace=False))

    def lock_tau_png(T_tmpl, m, kind, tag):
        """Square 300×300 warm-memo PNG lock (posterior requires square L)."""
        sw = banks9[m]["sqrt_w"]
        best_tau, best_sc = 0.16, -1e9
        T_sub = T_tmpl[q_ix]
        if kind == "T3":
            covs = session_covs9(m, stage_a_sessions, stage_a_reps, True)
            mean_cov = np.mean(covs, 0)
            Q = (flat_UT(banks9[m]["Y9_sess"][0][:, 2]) * sw)[q_ix]
            A = build_A_session(covs[0], mean_cov)
            L = exact_quad_ll(Q, T_sub, A)
        else:
            Q = (flat_UT(banks9[m]["Y9_sess"][stage_a_hold_t2].mean(1)) * sw)[q_ix]
            A = build_A_unlabeled(
                wflat(banks9[m]["Y9_sess"][stage_a_hold_t2], sw).reshape(2408, 4, -1)
            )
            L = exact_quad_ll(Q, T_sub, A)
        ids_sub = ids[q_ix]
        util_sub = util[np.ix_(q_ix, q_ix)]
        for tau in TAU_GRID:
            Ln, _ = global_norm(L)
            P = posterior(np.asarray(Ln, np.float32), float(tau))
            pred_loc = (P @ util_sub.T).argmax(1)
            pred_ids = ids_sub[pred_loc]
            png, _ = exact_png_mean(pred_ids, ids_sub, pix, memo, n_workers=4)
            if png > best_sc:
                best_sc, best_tau = png, tau
        log(f"  τ* {tag} {m} {kind}={best_tau} png300={best_sc:.2f}")
        return best_tau

    tau_star = {"Base_KRR_6U": {}, "Base_KRR_9U_rel": {}, "EXP112": {}}
    for m, Pred in (("mice1", P1A), ("mice2", P2A)):
        T_krr6 = emp_krr_6(m)
        T_krr9r = emp_krr_9(m, weighted=True)
        T_twin = flat_UT(Pred)
        # For 6U lock use 6U features on same inner split
        # Reuse PNG lock only for 9U models; for 6U use hybrid R20+hS on full inner (faster parity)
        def lock_tau_6(T_tmpl, kind):
            best_tau, best_sc = 0.16, -1e9
            if kind == "T3":
                covs = [within_cov(flat_UT(regs6[m][s][:, stage_a_reps]).reshape(2408, 2, -1)) for s in stage_a_sessions]
                mean_cov = np.mean(covs, 0)
                Q = flat_UT(regs6[m][0][:, 2])
                A = build_A_session(covs[0], mean_cov)
                L = exact_quad_ll(Q, T_tmpl, A)
            else:
                Q = flat_UT(regs6[m][stage_a_hold_t2].mean(1))
                A = build_A_unlabeled(flat_UT(regs6[m][stage_a_hold_t2]).reshape(2408, 4, -1))
                L = exact_quad_ll(Q, T_tmpl, A)
            for tau in TAU_GRID:
                Ln, _ = global_norm(L)
                h, _, _ = hybrid(Ln, ids, util, S, tau)
                sc = topk(Ln)["R20_pct"] + 0.01 * h
                if sc > best_sc:
                    best_sc, best_tau = sc, tau
            return best_tau

        tau_star["Base_KRR_6U"][m] = dict(T3=lock_tau_6(T_krr6, "T3"), T2=lock_tau_6(T_krr6, "T2"))
        tau_star["Base_KRR_9U_rel"][m] = dict(
            T3=lock_tau_png(T_krr9r, m, "T3", "9U_rel"),
            T2=lock_tau_png(T_krr9r, m, "T2", "9U_rel"),
        )
        tau_star["EXP112"][m] = dict(
            T3=lock_tau_png(T_twin, m, "T3", "EXP112"),
            T2=lock_tau_png(T_twin, m, "T2", "EXP112"),
        )

    ep1, ep2 = best_A["mice1"]["ep"], best_A["mice2"]["ep"]
    log(f"Stage A wall={time.time()-tA:.1f}s best_ep m1={ep1} m2={ep2}")
    report["stage_a"] = dict(
        best_epoch=dict(m1=ep1, m2=ep2),
        curve=curve_A,
        tau_star=tau_star,
        row_perm_max_diff=row_diff,
        wall=time.time() - tA,
        split="s1,s3→s2",
    )

    # ═══════════════ STAGE B: 3 seeds Fold-0 legal train ═══════════════
    print("\n=== STAGE B Fold-0 Full-Bank Refit (seeds 112,113,114) ===", flush=True)
    tB = time.time()
    Y_mean_B, Y_trials_B = {}, {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        chunks = [banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions]
        stack = np.concatenate(chunks, 1)  # G,9,U,9
        Y_mean_B[m] = (stack.mean(1) * sw.reshape(banks9[m]["U"], 9)).astype(np.float32)
        Y_trials_B[m] = (flat_UT(stack) * sw.reshape(1, 1, -1)).astype(np.float32)

    preds = {m: [] for m in MICE}
    for seed in (112, 113, 114):
        log(f"Stage B seed={seed} snap ep_m1={ep1} ep_m2={ep2}")
        model_s = JointMultiMouseTwin9U(
            Y_mean_B["mice1"].shape[1], Y_mean_B["mice2"].shape[1], T=T9, R=RANK
        ).to(device)
        model_s.init_sta(
            sta_masks_12(X, Y_mean_B["mice1"], np.arange(2408)),
            sta_masks_12(X, Y_mean_B["mice2"], np.arange(2408)),
        )
        max_ep = max(ep1, ep2)
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        U1, U2 = Y_mean_B["mice1"].shape[1], Y_mean_B["mice2"].shape[1]

        def prep(Ym):
            mu = Ym.mean(0)
            sd = np.maximum(Ym.std(0), 1e-3)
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
                y_r1 = Ytt["mice1"][ix, t1].reshape(len(ix), U1, T9)
                y_r2 = Ytt["mice2"][ix, t2].reshape(len(ix), U2, T9)
                l1 = loss_genCE(p1, Y1t[ix], y_r1, Wt["mice1"], log_s1, model_s.readout_m1)
                l2 = loss_genCE(p2, Y2t[ix], y_r2, Wt["mice2"], log_s2, model_s.readout_m2)
                opt.zero_grad()
                (l1 + l2).backward()
                opt.step()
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

    T_twin = {m: flat_UT(np.mean(preds[m], 0)) for m in MICE}
    np.savez_compressed(
        CACHE / "stage_b_T_twin.npz",
        mice1=T_twin["mice1"],
        mice2=T_twin["mice2"],
        ep1=ep1,
        ep2=ep2,
    )
    (CACHE / "tau_star.json").write_text(json.dumps(clean(tau_star), indent=2))
    (CACHE / "stage_a_curve.json").write_text(json.dumps(clean(curve_A), indent=2))
    log(f"Stage B wall={time.time()-tB:.1f}s")
    report["stage_b_wall"] = time.time() - tB

    # ═══════════════ OFFICIAL EVAL + REAL PNG ═══════════════
    print("\n=== Official Fold-0 Standalone REAL Exact PNG ===", flush=True)
    tE = time.time()

    arms_T = {
        "Base_KRR_6U": {m: emp_krr_6(m) for m in MICE},
        "Base_KRR_9U_rel": {m: emp_krr_9(m, weighted=True) for m in MICE},
        "EXP112_9U_STANDALONE": T_twin,
    }
    arm_tau = {
        "Base_KRR_6U": "Base_KRR_6U",
        "Base_KRR_9U_rel": "Base_KRR_9U_rel",
        "EXP112_9U_STANDALONE": "EXP112",
    }

    master = {"Task3_R1": {}, "Task2_s4": {}, "Task2_s4_dead025": {}}
    per_session_png = {}

    def run_T3_arm(arm_name, Tm, do_png: bool):
        master["Task3_R1"][arm_name] = {}
        per_session_png[arm_name] = {}
        for m in MICE:
            T = Tm[m]
            tau = tau_star[arm_tau[arm_name]][m]["T3"]
            if arm_name == "Base_KRR_6U":
                covs = [within_cov(flat_UT(regs6[m][s][:, tr_reps]).reshape(2408, 3, -1)) for s in tr_sessions]
                mean_cov = np.mean(covs, 0)
                packs, preds_all, truths = [], [], []
                for si, s in enumerate(tr_sessions):
                    Q = flat_UT(regs6[m][s][:, 3])
                    A = build_A_session(covs[si], mean_cov)
                    pack = score_pack(Q, T, A, ids, util, S, tau)
                    packs.append(pack)
                    preds_all.append(pack["pred"])
                    truths.append(ids)
                    if do_png:
                        png_s, _ = exact_png_mean(pack["pred"], ids, pix, memo)
                        per_session_png[arm_name][f"{m}_s{s}"] = png_s
            else:
                sw = banks9[m]["sqrt_w"]
                covs = [
                    within_cov(wflat(banks9[m]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1))
                    for s in tr_sessions
                ]
                mean_cov = np.mean(covs, 0)
                packs, preds_all, truths = [], [], []
                for si, s in enumerate(tr_sessions):
                    Q = flat_UT(banks9[m]["Y9_sess"][s][:, 3]) * sw
                    A = build_A_session(covs[si], mean_cov)
                    pack = score_pack(Q, T, A, ids, util, S, tau)
                    packs.append(pack)
                    preds_all.append(pack["pred"])
                    truths.append(ids)
                    if do_png:
                        png_s, _ = exact_png_mean(pack["pred"], ids, pix, memo)
                        per_session_png[arm_name][f"{m}_s{s}"] = png_s

            agg = {
                k: float(np.mean([p[k] for p in packs]))
                for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S")
            }
            pred_cat = np.concatenate(preds_all)
            agg["unique_preds"] = int(len(np.unique(pred_cat)))
            agg["tau"] = tau
            if do_png:
                gt_cat = np.concatenate(truths)
                png_mean, _ = exact_png_mean(pred_cat, gt_cat, pix, memo)
                agg["exact_PNG"] = png_mean
                agg["exact_PNG_sessions"] = {
                    f"s{s}": per_session_png[arm_name][f"{m}_s{s}"] for s in tr_sessions
                }
                assert abs(png_mean - agg["hybrid_S"]) > 0.5, (
                    f"ANTI-SHORTCUT FAIL {arm_name} {m}: png={png_mean} hS={agg['hybrid_S']}"
                )
            assert agg["unique_preds"] >= 600, (arm_name, m, agg["unique_preds"])
            master["Task3_R1"][arm_name][m] = agg
            log(
                f"T3 {arm_name} {m}: pre={agg['Top1_pct']:.1f}/{agg['R20_pct']:.1f}/{agg['R100_pct']:.1f} "
                f"postT1={agg['Top1_post_pct']:.1f} uniq={agg['unique_preds']} hS={agg['hybrid_S']:.2f}"
                + (f" PNG={agg.get('exact_PNG', float('nan')):.2f}" if do_png else "")
            )

    def run_T2_arm(arm_name, Tm, dead: bool, do_png: bool, key: str):
        master[key][arm_name] = {}
        for m in MICE:
            T = Tm[m].copy()
            tau = tau_star[arm_tau[arm_name]][m]["T2"]
            if arm_name == "Base_KRR_6U":
                Q = flat_UT(regs6[m][3].mean(1))
                A = A_s4_6(m)
            else:
                sw = banks9[m]["sqrt_w"].copy()
                if dead:
                    sw = sw * dead_sw[m]
                Q = flat_UT(banks9[m]["Y9_sess"][3].mean(1)) * sw
                A = A_s4_9(m, weighted=True, dead=dead)
            pack = score_pack(Q, T, A, ids, util, S, tau)
            agg = {k: pack[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique_preds")}
            agg["tau"] = tau
            agg["transductive"] = bool(dead)
            if do_png:
                png_mean, _ = exact_png_mean(pack["pred"], ids, pix, memo)
                agg["exact_PNG"] = png_mean
                assert abs(png_mean - agg["hybrid_S"]) > 0.5, (
                    f"ANTI-SHORTCUT FAIL T2 {arm_name} {m}: png={png_mean} hS={agg['hybrid_S']}"
                )
            assert agg["unique_preds"] >= 600, (arm_name, m, agg["unique_preds"])
            master[key][arm_name][m] = agg
            log(
                f"T2{'+dead' if dead else ''} {arm_name} {m}: "
                f"pre={agg['Top1_pct']:.1f}/{agg['R20_pct']:.1f}/{agg['R100_pct']:.1f} "
                f"postT1={agg['Top1_post_pct']:.1f} uniq={agg['unique_preds']} hS={agg['hybrid_S']:.2f}"
                + (f" PNG={agg.get('exact_PNG', float('nan')):.2f}" if do_png else "")
            )

    # Essential outer arms with REAL PNG
    for arm in ("Base_KRR_6U", "Base_KRR_9U_rel", "EXP112_9U_STANDALONE"):
        run_T3_arm(arm, arms_T[arm], do_png=True)
        run_T2_arm(arm, arms_T[arm], dead=False, do_png=True, key="Task2_s4")
    for arm in ("Base_KRR_9U_rel", "EXP112_9U_STANDALONE"):
        run_T2_arm(arm, arms_T[arm], dead=True, do_png=True, key="Task2_s4_dead025")

    # True R=1 sanity vs EXP111 (official Base_KRR_6U Task3)
    for m in MICE:
        t1 = master["Task3_R1"]["Base_KRR_6U"][m]["Top1_pct"]
        r100 = master["Task3_R1"]["Base_KRR_6U"][m]["R100_pct"]
        assert t1 < 15.0, (m, t1)
        assert abs(r100 - EXP111_R100[m]) < 0.5, (m, r100, EXP111_R100[m])
        log(f"True R=1 sanity {m}: Top1={t1:.2f}<15 R100={r100:.2f}≈{EXP111_R100[m]} PASS")

    # NegCtrl 500 queries — permute T_twin rows (non-square → temp-softmax, no Sinkhorn)
    rng_neg = np.random.default_rng(112)
    neg_ix = np.sort(rng_neg.choice(2408, size=500, replace=False))
    Tsh = T_twin["mice1"][rng_neg.permutation(2408)]
    sw = banks9["mice1"]["sqrt_w"]
    Qn = (flat_UT(banks9["mice1"]["Y9_sess"][0][:, 3]) * sw)[neg_ix]
    covs = session_covs9("mice1", tr_sessions, tr_reps, True)
    An = build_A_session(covs[0], np.mean(covs, 0))
    Ln, _ = global_norm(exact_quad_ll(Qn, Tsh, An))
    tau_n = tau_star["EXP112"]["mice1"]["T3"]
    ids_sub = ids[neg_ix]
    x = Ln - Ln.mean(1, keepdims=True)
    scale = max(float(np.median(x.std(1))) * float(tau_n), 1e-5)
    kernel = np.exp(np.clip((x - x.max(1, keepdims=True)) / scale, -60, 0))
    P = (kernel / kernel.sum(1, keepdims=True)).astype(np.float32)
    pred_loc = (P @ util.T).argmax(1)
    pred_ids = ids[pred_loc]
    neg_png, _ = exact_png_mean(pred_ids, ids_sub, pix, memo)
    assert neg_png <= 14.5, neg_png
    log(f"NegCtrl_exact_PNG={neg_png:.2f} <=14.5 PASS")
    report["NegCtrl_exact_PNG"] = neg_png

    # Master table print
    print(
        f"\n{'task':12s} | {'model':24s} | {'m1 pre T1/R20/R100 post':22s} | "
        f"{'m2 pre T1/R20/R100 post':22s} | uniq | hybrid_S | REAL_PNG m1/m2/mean | ΔKRR9 | Δship",
        flush=True,
    )

    def print_task(task_key, shipped, base_arm="Base_KRR_9U_rel"):
        base_mean = 0.5 * (
            master[task_key][base_arm]["mice1"]["exact_PNG"]
            + master[task_key][base_arm]["mice2"]["exact_PNG"]
        )
        for arm in master[task_key]:
            m1 = master[task_key][arm]["mice1"]
            m2 = master[task_key][arm]["mice2"]
            png_mean = 0.5 * (m1["exact_PNG"] + m2["exact_PNG"])
            h_mean = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
            print(
                f"{task_key:12s} | {arm:24s} | "
                f"{m1['Top1_pct']:4.1f}/{m1['R20_pct']:5.1f}/{m1['R100_pct']:5.1f} {m1['Top1_post_pct']:5.1f} | "
                f"{m2['Top1_pct']:4.1f}/{m2['R20_pct']:5.1f}/{m2['R100_pct']:5.1f} {m2['Top1_post_pct']:5.1f} | "
                f"{int(m1['unique_preds']):4d}/{int(m2['unique_preds']):4d} | "
                f"{m1['hybrid_S']:5.2f}/{m2['hybrid_S']:5.2f}/{h_mean:5.2f} | "
                f"{m1['exact_PNG']:5.2f}/{m2['exact_PNG']:5.2f}/{png_mean:5.2f} | "
                f"{png_mean-base_mean:+5.2f} | {png_mean-shipped['mean']:+5.2f}",
                flush=True,
            )

    print_task("Task3_R1", SHIPPED_T3)
    print_task("Task2_s4", SHIPPED_T2)
    print_task("Task2_s4_dead025", SHIPPED_T2)

    print("\n-- Per-session Task3 REAL Exact PNG --", flush=True)
    for arm in ("Base_KRR_6U", "Base_KRR_9U_rel", "EXP112_9U_STANDALONE"):
        for m in MICE:
            for s in tr_sessions:
                png = per_session_png[arm][f"{m}_s{s}"]
                ref = EXP70_SESS[m][s]
                print(
                    f"{arm:24s} {m}_s{s}: PNG={png:.2f} vs exp70={ref:.2f} Δ={png-ref:+.2f}",
                    flush=True,
                )

    # Verdict
    def png_mean(task, arm):
        return 0.5 * (
            master[task][arm]["mice1"]["exact_PNG"] + master[task][arm]["mice2"]["exact_PNG"]
        )

    exp_t3 = png_mean("Task3_R1", "EXP112_9U_STANDALONE")
    base_t3 = png_mean("Task3_R1", "Base_KRR_9U_rel")
    # Prefer dead025 for T2 if better
    exp_t2_ind = png_mean("Task2_s4", "EXP112_9U_STANDALONE")
    exp_t2_dead = png_mean("Task2_s4_dead025", "EXP112_9U_STANDALONE")
    base_t2_ind = png_mean("Task2_s4", "Base_KRR_9U_rel")
    base_t2_dead = png_mean("Task2_s4_dead025", "Base_KRR_9U_rel")
    exp_t2 = max(exp_t2_ind, exp_t2_dead)
    base_t2 = max(base_t2_ind, base_t2_dead)

    beats_both = (exp_t3 > base_t3) and (exp_t2 > base_t2)
    clears = (exp_t3 >= 22.0) or (exp_t2 >= 38.0)
    if beats_both and clears:
        verdict = "PROMOTE_TO_RUNPOD_SCALE"
    elif beats_both or (exp_t3 > base_t3) or (exp_t2 > base_t2):
        verdict = "ITERATE"
    else:
        verdict = "KILL"

    print(f"\nVERDICT = {verdict}", flush=True)
    print(
        f"  EXP112 T3 PNG={exp_t3:.3f} vs KRR9rel={base_t3:.3f} | "
        f"T2 PNG={exp_t2:.3f} (ind={exp_t2_ind:.3f} dead={exp_t2_dead:.3f}) vs KRR={base_t2:.3f}",
        flush=True,
    )

    report.update(
        dict(
            gates=dict(
                memo_seed_size=len(memo),
                quad_ll_err=max_err,
                Y9_mean_parity=y9_parity,
                row_perm_max_diff=row_diff,
                NegCtrl_exact_PNG=neg_png,
                best_epoch=dict(m1=ep1, m2=ep2),
                tau_star=tau_star,
                n_params=n_params,
                D6=D6,
                D9=D9,
                True_R1_sanity=step0["Task3_R1"]["Base_KRR_6U"],
            ),
            master=master,
            per_session_png=per_session_png,
            stage_a_curve=curve_A,
            verdict=verdict,
            wall_total=time.time() - t_all,
            wall_eval=time.time() - tE,
            png_summary=dict(
                exp_t3=exp_t3, base_t3=base_t3,
                exp_t2=exp_t2, exp_t2_ind=exp_t2_ind, exp_t2_dead=exp_t2_dead, base_t2=base_t2,
            ),
        )
    )
    memo.save()
    out = OUT / "REPORT_exp112_tl.json"
    out.write_text(json.dumps(clean(report), indent=2))
    print(f"\n=== STOP wall={report['wall_total']:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
