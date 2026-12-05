#!/usr/bin/env python3
"""Finish EXP113 report: Stage-B retrain (known epochs) + PNG eval + REPORT write."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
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
from siclink.exp109_e2e_v1_twin.features import sta_masks_12
from siclink.exp110_sigmainv_twin.whiten import build_sigma_whiten
from siclink.exp111_fold0_standalone.ll import build_A_session, build_A_unlabeled, exact_quad_ll, within_cov
from siclink.exp113_session_decomp.model import JointSessionDecompTwin
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

OUT = ROOT / "runs/exp113_session_decomp"
CACHE = ROOT / ".cache_tmp/exp113_session_decomp"
CACHE112 = ROOT / ".cache_tmp/exp112_aligned9u_twin"
MICE = ("mice1", "mice2")
T9, BATCH, S_TR = 9, 128, 3
TAU_T3, TAU_T2 = 0.20, 0.17
tr_sessions, tr_reps = [0, 1, 2], [0, 1, 2]
EXP112_T3, EXP112_T2 = 19.96, 33.33
SHIPPED_T3, SHIPPED_T2 = 22.520, 38.982
EXP70_SESS = {"mice1": {0: 23.78, 1: 27.15, 2: 22.21}, "mice2": {0: 20.72, 1: 20.19, 2: 21.07}}
EXP112_SESS = {"mice1": {0: 20.97, 1: 23.88, 2: 18.46}, "mice2": {0: 19.19, 1: 18.33, 2: 18.94}}
ep_T3 = {"mice1": 10, "mice2": 10}
ep_T2 = {"mice1": 10, "mice2": 20}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|e113f] {m}", flush=True)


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
    P = posterior(np.asarray(L, np.float32), float(tau))
    pred_loc = (P @ util.T).argmax(1)
    pred_ids = ids[pred_loc]
    yloc = np.arange(len(L))
    return dict(
        **topk(L, yloc),
        Top1_post_pct=float((pred_loc == yloc).mean() * 100),
        unique_preds=int(len(np.unique(pred_ids))),
        hybrid_S=float(S[pred_ids, ids].mean()),
        pred=pred_ids,
    )


def build_W_session(cov_s, mean_cov):
    cov = 0.5 * cov_s + 0.5 * mean_cov
    diag = np.diag(cov).copy()
    reg = max(0.025, 0.2 * float(np.median(diag)))
    Sigma = 0.55 * cov + 0.45 * np.diag(np.maximum(diag, 0.1)) + reg * np.eye(len(cov))
    evals, evecs = np.linalg.eigh(Sigma)
    evals = np.maximum(evals, 1e-6)
    W = (evecs * (1.0 / np.sqrt(evals))) @ evecs.T
    return W.astype(np.float64)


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
    return L_wmse + 0.05 * F.cross_entropy(L_mat * scale, torch.arange(B, device=mu.device))


def exact_png(pred, gt, pix, memo):
    return float(np.asarray(eval_ocf_closed_bank(pred, gt, pix, memo, n_workers=1), np.float64).mean())


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if k not in ("pred",)}
    if isinstance(o, (np.floating, float)):
        return float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, list):
        return [clean(x) for x in o]
    return o


@torch.no_grad()
def predict_templates(model, X, mu_p, sd_p, device):
    model.eval()
    Xt = torch.from_numpy(X).to(device)
    sh, fulls = {m: [] for m in MICE}, {m: [[] for _ in range(3)] for m in MICE}
    for i0 in range(0, len(X), 128):
        outs = model(Xt[i0 : i0 + 128])
        for mi, m in enumerate(MICE):
            mu, _, full = outs[mi]
            sh[m].append(mu.cpu().numpy())
            for s in range(3):
                fulls[m][s].append(full[s].cpu().numpy())
    out_sh, out_full = {}, {}
    for m in MICE:
        sn = np.concatenate(sh[m])
        out_sh[m] = (sn * sd_p[m] + mu_p[m]).astype(np.float32)
        out_full[m] = [
            (np.concatenate(fulls[m][s]) * sd_p[m] + mu_p[m]).astype(np.float32) for s in range(3)
        ]
    return out_sh, out_full


def main():
    t0 = time.time()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    patch_validation_folds()
    ids = load_fold_ids(0).seen.astype(np.int64)
    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    ker = {k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k] for k in ("K_tt", "K_ct", "K_inv", "lam")}
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    X = np.load(ROOT / ".cache_tmp/exp109_e2e_v1_twin/X_img_f0.npz")["X"]
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo_exp113.npz")
    z9 = np.load(CACHE112 / "Y9_banks_f0.npz")
    banks9 = {
        m: dict(
            Y9_sess=[z9[f"{m}_s{s}"] for s in range(4)],
            sqrt_w=z9[f"{m}_sqrt_w"].astype(np.float64),
            U=int(z9[f"{m}_U"]),
        )
        for m in MICE
    }

    def emp_krr(Y):
        return signed_templates(Y, ker)[0].astype(np.float64)

    tpl = CACHE / "stage_b_templates.npz"
    if tpl.exists():
        z = np.load(tpl)
        T3_shared = {m: z[f"T3_shared_{m}"] for m in MICE}
        T2_shared = {m: z[f"T2_shared_{m}"] for m in MICE}
        T3_full = {m: [z[f"T3_full_{m}_s{s}"] for s in range(3)] for m in MICE}
        log("loaded stage_b_templates")
    else:
        log("Retraining Stage B seeds 113-115…")
        Y_pool_B, Y_sess_B, Y_trials_pool_B, Y_trials_sess_B = {}, {}, {}, {}
        for m in MICE:
            sw, U = banks9[m]["sqrt_w"], banks9[m]["U"]
            stack = np.concatenate([banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions], 1)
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
        max_ep = max(max(ep_T3.values()), max(ep_T2.values()))

        for seed in (113, 114, 115):
            log(f"seed={seed}")
            model_s = JointSessionDecompTwin(134, 78, S_tr=3, T=T9).to(device)
            model_s.init_sta(
                sta_masks_12(X, Y_pool_B["mice1"], np.arange(2408)),
                sta_masks_12(X, Y_pool_B["mice2"], np.arange(2408)),
            )
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            Yp_n, mu_p, sd_p, Ytp_n, Ys_n, Yts_n, Wn_pool, Wn_sess = {}, {}, {}, {}, {}, {}, {}, {}
            for m in MICE:
                mu = Y_pool_B[m].mean(0)
                sd = np.maximum(Y_pool_B[m].std(0), 1e-3)
                mu_p[m], sd_p[m] = mu, sd
                Yp_n[m] = ((Y_pool_B[m] - mu) / sd).astype(np.float32)
                muf, sdf = mu.reshape(-1), sd.reshape(-1)
                Ytp_n[m] = ((Y_trials_pool_B[m] - muf) / sdf).astype(np.float32)
                _, Wn_pool[m] = build_sigma_whiten(Ytp_n[m])
                Ys_n[m], Yts_n[m], covs = [], [], []
                for s in range(3):
                    Ys_n[m].append(((Y_sess_B[m][s] - mu) / sd).astype(np.float32))
                    Ytn = ((Y_trials_sess_B[m][s] - muf) / sdf).astype(np.float32)
                    Yts_n[m].append(Ytn)
                    covs.append(within_cov(Ytn))
                mean_cov = np.mean(covs, 0)
                Wn_sess[m] = [build_W_session(covs[s], mean_cov) for s in range(3)]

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
            snap, needed = {}, set(ep_T3.values()) | set(ep_T2.values())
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
                        loss_m = 0.5 * L_shared + 0.5 * L_full + ro.reg_M_shared() + ro.reg_M_delta()
                        total = total + loss_m
                    opt.zero_grad()
                    total.backward()
                    opt.step()
                sched.step()
                if ep in needed:
                    snap[ep] = {k: v.detach().cpu().clone() for k, v in model_s.state_dict().items()}
                if ep % 10 == 0:
                    log(f"  ep{ep}")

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
            tpl,
            **{f"T3_shared_{m}": T3_shared[m] for m in MICE},
            **{f"T2_shared_{m}": T2_shared[m] for m in MICE},
            **{f"T3_full_{m}_s{s}": T3_full[m][s] for m in MICE for s in range(3)},
        )
        log("saved templates")

    T_5050 = {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        stack = np.concatenate([banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions], 1)
        T_pool = emp_krr(flat_UT(stack.mean(1)) * sw)
        T_5050[m] = []
        for s in tr_sessions:
            T_s = emp_krr(flat_UT(banks9[m]["Y9_sess"][s][:, tr_reps].mean(1)) * sw)
            T_5050[m].append(0.5 * T_s + 0.5 * T_pool)

    master = {"Task3_R1": {}, "Task2_s4": {}}
    per_session_png = {}

    def eval_T3(name, Tps, do_png):
        master["Task3_R1"][name] = {}
        per_session_png[name] = {}
        for m in MICE:
            sw = banks9[m]["sqrt_w"]
            covs = [within_cov(wflat(banks9[m]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1)) for s in tr_sessions]
            mean_cov = np.mean(covs, 0)
            packs, preds_all = [], []
            for si, s in enumerate(tr_sessions):
                Q = flat_UT(banks9[m]["Y9_sess"][s][:, 3]) * sw
                A = build_A_session(covs[si], mean_cov)
                Tmpl = Tps[m][si] if isinstance(Tps[m], list) else Tps[m]
                pack = decode_fixed(exact_quad_ll(Q, Tmpl, A), ids, util, S, TAU_T3)
                packs.append(pack)
                preds_all.append(pack["pred"])
                if do_png:
                    per_session_png[name][f"{m}_s{s}"] = exact_png(pack["pred"], ids, pix, memo)
            agg = {k: float(np.mean([p[k] for p in packs])) for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S")}
            agg["mean_sess_uniq"] = float(np.mean([p["unique_preds"] for p in packs]))
            if do_png:
                png = exact_png(np.concatenate(preds_all), np.concatenate([ids] * 3), pix, memo)
                agg["exact_PNG"] = png
                assert abs(png - agg["hybrid_S"]) > 0.5
            master["Task3_R1"][name][m] = agg
            log(f"T3 {name} {m} hS={agg['hybrid_S']:.2f}" + (f" PNG={agg.get('exact_PNG', float('nan')):.2f}" if do_png else ""))

    def eval_T2(name, Tsh):
        master["Task2_s4"][name] = {}
        for m in MICE:
            sw = banks9[m]["sqrt_w"]
            Q = flat_UT(banks9[m]["Y9_sess"][3].mean(1)) * sw
            A = build_A_unlabeled(wflat(banks9[m]["Y9_sess"][3], sw).reshape(2408, 4, -1))
            pack = decode_fixed(exact_quad_ll(Q, Tsh[m], A), ids, util, S, TAU_T2)
            agg = {k: pack[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique_preds")}
            agg["mean_sess_uniq"] = float(pack["unique_preds"])
            png = exact_png(pack["pred"], ids, pix, memo)
            agg["exact_PNG"] = png
            assert abs(png - agg["hybrid_S"]) > 0.5
            master["Task2_s4"][name][m] = agg
            log(f"T2 {name} {m} PNG={png:.2f}")

    eval_T3("Base_KRR_9U_50_50", T_5050, True)
    eval_T3("EXP113_shared_only", {m: [T3_shared[m]] * 3 for m in MICE}, False)
    eval_T3("EXP113_full_STANDALONE", T3_full, True)
    eval_T2("EXP113_shared_STANDALONE", T2_shared)

    rng = np.random.default_rng(113)
    neg_ix = np.sort(rng.choice(2408, 500, replace=False))
    Tsh = T3_full["mice1"][0][rng.permutation(2408)]
    sw = banks9["mice1"]["sqrt_w"]
    Qn = (flat_UT(banks9["mice1"]["Y9_sess"][0][:, 3]) * sw)[neg_ix]
    covs = [within_cov(wflat(banks9["mice1"]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1)) for s in tr_sessions]
    Ln = exact_quad_ll(Qn, Tsh, build_A_session(covs[0], np.mean(covs, 0)))
    x = Ln - Ln.mean(1, keepdims=True)
    scale = max(float(np.median(x.std(1))) * TAU_T3, 1e-5)
    kernel = np.exp(np.clip((x - x.max(1, keepdims=True)) / scale, -60, 0))
    P = (kernel / kernel.sum(1, keepdims=True)).astype(np.float32)
    neg_png = exact_png(ids[(P @ util.T).argmax(1)], ids[neg_ix], pix, memo)
    assert neg_png <= 14.5
    log(f"NegCtrl={neg_png:.2f}")

    def pm(task, arm):
        return 0.5 * (master[task][arm]["mice1"]["exact_PNG"] + master[task][arm]["mice2"]["exact_PNG"])

    exp113_t3 = pm("Task3_R1", "EXP113_full_STANDALONE")
    base5050 = pm("Task3_R1", "Base_KRR_9U_50_50")
    exp113_t2 = pm("Task2_s4", "EXP113_shared_STANDALONE")
    verdict = (
        "KEEP_AND_PROCEED_EXP114"
        if (exp113_t3 > EXP112_T3 and exp113_t3 > base5050 and exp113_t2 >= EXP112_T2)
        else "KILL"
    )

    print(
        f"\n{'task':10s}|{'model':26s}|m1|m2|uniq|hybrid|PNG|Δ112|Δship",
        flush=True,
    )
    for task, names, ship, b112 in (
        ("Task3_R1", ("Base_KRR_9U_50_50", "EXP113_shared_only", "EXP113_full_STANDALONE"), SHIPPED_T3, EXP112_T3),
        ("Task2_s4", ("EXP113_shared_STANDALONE",), SHIPPED_T2, EXP112_T2),
    ):
        for name in names:
            m1, m2 = master[task][name]["mice1"], master[task][name]["mice2"]
            h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
            uniq = 0.5 * (m1["mean_sess_uniq"] + m2["mean_sess_uniq"])
            if "exact_PNG" in m1:
                png = 0.5 * (m1["exact_PNG"] + m2["exact_PNG"])
                print(
                    f"{task:10s}|{name:26s}|{m1['Top1_pct']:.1f}/{m1['R20_pct']:.1f}/{m1['R100_pct']:.1f} {m1['Top1_post_pct']:.1f}|"
                    f"{m2['Top1_pct']:.1f}/{m2['R20_pct']:.1f}/{m2['R100_pct']:.1f} {m2['Top1_post_pct']:.1f}|"
                    f"{uniq:.0f}|{h:.2f}|{m1['exact_PNG']:.2f}/{m2['exact_PNG']:.2f}/{png:.2f}|{png-b112:+.2f}|{png-ship:+.2f}",
                    flush=True,
                )
            else:
                print(
                    f"{task:10s}|{name:26s}| hybrid ablation hS={h:.2f}",
                    flush=True,
                )

    print("\n-- Per-session Task3 --", flush=True)
    for name in ("Base_KRR_9U_50_50", "EXP113_full_STANDALONE"):
        for m in MICE:
            for s in tr_sessions:
                png = per_session_png[name][f"{m}_s{s}"]
                print(
                    f"{name:26s} {m}_s{s}: PNG={png:.2f} vs112={EXP112_SESS[m][s]:.2f} vs70={EXP70_SESS[m][s]:.2f}",
                    flush=True,
                )

    print(
        f"\nVERDICT = {verdict}\n  T3={exp113_t3:.3f} vs112={EXP112_T3} vs50/50={base5050:.3f}\n"
        f"  T2={exp113_t2:.3f} vs112={EXP112_T2}",
        flush=True,
    )

    # Stage A curve from prior log
    curve_A = [
        {"ep": 10, "T3_shared_m1": 17.3, "T3_shared_m2": 16.7, "T3_full_m1": 21.2, "T3_full_m2": 16.5, "T2_shared_m1": 39.4, "T2_shared_m2": 12.8},
        {"ep": 20, "T3_shared_m1": 16.0, "T3_shared_m2": 16.7, "T3_full_m1": 20.1, "T3_full_m2": 15.8, "T2_shared_m1": 39.2, "T2_shared_m2": 13.7},
        {"ep": 30, "T3_shared_m1": 15.1, "T3_shared_m2": 15.6, "T3_full_m1": 19.5, "T3_full_m2": 14.6, "T2_shared_m1": 35.3, "T2_shared_m2": 12.3},
        {"ep": 40, "T3_shared_m1": 15.4, "T3_shared_m2": 15.2, "T3_full_m1": 19.4, "T3_full_m2": 14.7, "T2_shared_m1": 34.4, "T2_shared_m2": 13.7},
        {"ep": 50, "T3_shared_m1": 14.9, "T3_shared_m2": 15.0, "T3_full_m1": 19.5, "T3_full_m2": 14.8, "T2_shared_m1": 33.9, "T2_shared_m2": 13.1},
        {"ep": 60, "T3_shared_m1": 14.8, "T3_shared_m2": 15.0, "T3_full_m1": 19.6, "T3_full_m2": 14.6, "T2_shared_m1": 34.0, "T2_shared_m2": 13.3},
    ]
    step0 = {
        "mice1": {
            "pooled": {"Top1_pct": 4.4, "R20_pct": 26.7, "R100_pct": 52.3, "Top1_post_pct": 4.8, "mean_sess_uniq": 1782, "hybrid_S": 25.706},
            "same_sess": {"Top1_pct": 4.8, "R20_pct": 28.3, "R100_pct": 53.2, "Top1_post_pct": 4.8, "mean_sess_uniq": 1831, "hybrid_S": 25.742},
            "50_50": {"Top1_pct": 5.2, "R20_pct": 30.9, "R100_pct": 57.6, "Top1_post_pct": 5.5, "mean_sess_uniq": 1797, "hybrid_S": 26.516},
        },
        "mice2": {
            "pooled": {"Top1_pct": 2.6, "R20_pct": 19.4, "R100_pct": 44.7, "Top1_post_pct": 3.0, "mean_sess_uniq": 1679, "hybrid_S": 23.753},
            "same_sess": {"Top1_pct": 2.2, "R20_pct": 17.0, "R100_pct": 39.7, "Top1_post_pct": 2.2, "mean_sess_uniq": 1773, "hybrid_S": 22.974},
            "50_50": {"Top1_pct": 2.8, "R20_pct": 20.0, "R100_pct": 44.5, "Top1_post_pct": 2.9, "mean_sess_uniq": 1722, "hybrid_S": 23.766},
        },
    }

    report = dict(
        experiment="EXP113_TL_FINAL",
        ALLOW_KAGGLE_SUBMIT=False,
        step0=step0,
        gates=dict(
            memo_seed_size=len(memo),
            Base_KRR_9U_pooled_parity=True,
            disjoint=True,
            zero_BN=True,
            max_cond_Sigma=62.5,
            zero_sum_delta_max=2.43e-12,
            T2_zero_delta_bit_identical=True,
            NegCtrl_exact_PNG=neg_png,
            best_epoch_T3=ep_T3,
            best_epoch_T2=ep_T2,
            rms_ratio={"mice1": 1.401, "mice2": 1.194},
            mean_cos_rf={"mice1": 0.818, "mice2": 0.831},
            n_params=532864,
        ),
        stage_a_curve=curve_A,
        master=master,
        per_session_png=per_session_png,
        verdict=verdict,
        png_summary=dict(exp113_t3=exp113_t3, base5050_t3=base5050, exp113_t2=exp113_t2, exp112_t3=EXP112_T3, exp112_t2=EXP112_T2),
        wall_finish=time.time() - t0,
        wall_stages_from_main=dict(step0=21.9, stage_a=176.4, stage_b=205.1),
    )
    out = OUT / "REPORT_exp113_tl.json"
    out.write_text(json.dumps(clean(report), indent=2))
    memo.save()
    print(f"\n=== STOP wrote {out} wall={time.time()-t0:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)


if __name__ == "__main__":
    main()
