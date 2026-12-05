#!/usr/bin/env python3
"""Finish EXP112 REPORT from cached Stage-B T_twin + warm memo (spawn-safe file)."""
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
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import signed_templates
from scripts.exp50_temporal_filters import time_bank
from siclink.exp28_krr_assign.features import WINDOWS
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp111_fold0_standalone.ll import (
    build_A_session,
    build_A_unlabeled,
    exact_quad_ll,
    global_norm,
    within_cov,
)
from siclink.exp112_aligned9u_twin.features import s4_dead_sqrt_w
from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank

OUT = ROOT / "runs/exp112_aligned9u_twin"
CACHE = ROOT / ".cache_tmp/exp112_aligned9u_twin"
MICE = ("mice1", "mice2")
N_WIN = len(WINDOWS)
tr_sessions = [0, 1, 2]
tr_reps = [0, 1, 2]
SHIPPED_T3 = {"mice1": 24.380, "mice2": 20.659, "mean": 22.520}
SHIPPED_T2 = {"mice1": 46.437, "mice2": 31.526, "mean": 38.982}
EXP70_SESS = {
    "mice1": {0: 23.78, 1: 27.15, 2: 22.21},
    "mice2": {0: 20.72, 1: 20.19, 2: 21.07},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e112f] {msg}", flush=True)


def flat_UT(Y):
    return Y.reshape(*Y.shape[:-2], -1)


def topk(L, yloc=None):
    if yloc is None:
        yloc = np.arange(L.shape[0])
    order = np.argsort(-L, 1)
    return {
        "Top1_pct": float((order[:, 0] == yloc).mean() * 100),
        "R20_pct": float((order[:, :20] == yloc[:, None]).any(1).mean() * 100),
        "R100_pct": float((order[:, :100] == yloc[:, None]).any(1).mean() * 100),
    }


def hybrid(Ln, ids, util, S, tau):
    P = posterior(np.asarray(Ln, np.float32), float(tau))
    ploc = (P @ util.T).argmax(1)
    pred = ids[ploc]
    return float(S[pred, ids].mean()), pred, ploc


def score_pack(Q, T, A, ids, util, S, tau):
    L = exact_quad_ll(Q, T, A)
    Ln, _ = global_norm(L)
    tk = topk(Ln)
    h, pred, ploc = hybrid(Ln, ids, util, S, tau)
    return dict(
        **tk,
        Top1_post_pct=float((ploc == np.arange(len(ploc))).mean() * 100),
        hybrid_S=h,
        unique_preds=int(len(np.unique(pred))),
        pred=pred,
    )


def exact_png_mean(pred, gt, pix, memo):
    sc = np.asarray(eval_ocf_closed_bank(pred, gt, pix, memo, n_workers=1), np.float64)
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
    return o


def main():
    t0 = time.time()
    patch_validation_folds()
    ids = load_fold_ids(0).seen.astype(np.int64)
    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    raw = {m: [zraw[f"{m}_s{i}"] for i in range(4)] for m in MICE}
    ker = {
        k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k]
        for k in ("K_tt", "K_ct", "K_inv", "lam")
    }
    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo_exp112.npz")
    log(f"memo size={len(memo)}")

    z = np.load(CACHE / "Y9_banks_f0.npz")
    banks9 = {
        m: dict(
            Y9_sess=[z[f"{m}_s{s}"] for s in range(4)],
            sqrt_w=z[f"{m}_sqrt_w"],
            U=int(z[f"{m}_U"]),
            D=int(z[f"{m}_D"]),
        )
        for m in MICE
    }
    dead_sw = {m: s4_dead_sqrt_w(banks9[m]["Y9_sess"][3]) for m in MICE}
    D9 = {m: banks9[m]["D"] for m in MICE}

    def extract_regs_6u(raw_days):
        out = []
        for raw_s in raw_days:
            p = raw_s.reshape(-1, *raw_s.shape[-2:]).mean(0)
            reg, _ = time_bank(raw_s, p)
            G, R, U = raw_s.shape[:3]
            out.append(reg.reshape(G, R, U, N_WIN).astype(np.float32))
        return out

    regs6 = {m: extract_regs_6u(raw[m]) for m in MICE}

    def wflat(Y, sw):
        return flat_UT(Y) * sw.reshape(1, 1, -1)

    def emp_krr_6(m):
        stack = np.concatenate([regs6[m][s][:, tr_reps] for s in tr_sessions], 1)
        return signed_templates(flat_UT(stack.mean(1)), ker)[0].astype(np.float64)

    def emp_krr_9(m):
        stack = np.concatenate([banks9[m]["Y9_sess"][s][:, tr_reps] for s in tr_sessions], 1)
        emp = flat_UT(stack.mean(1)) * banks9[m]["sqrt_w"]
        return signed_templates(emp, ker)[0].astype(np.float64)

    tau_star = json.loads((CACHE / "tau_star.json").read_text())
    # refresh Base_KRR_6U tau from lock used in finish (keep 9U/EXP112 from Stage A)
    def lock_tau_6(m, T_tmpl, kind):
        TAU_GRID = (0.06, 0.09, 0.12, 0.16, 0.22, 0.30)
        best_tau, best_sc = 0.16, -1e9
        sa, hold, reps = [0, 2], 1, [0, 1]
        if kind == "T3":
            covs = [within_cov(flat_UT(regs6[m][s][:, reps]).reshape(2408, 2, -1)) for s in sa]
            Q = flat_UT(regs6[m][0][:, 2])
            A = build_A_session(covs[0], np.mean(covs, 0))
            L = exact_quad_ll(Q, T_tmpl, A)
        else:
            Q = flat_UT(regs6[m][hold].mean(1))
            A = build_A_unlabeled(flat_UT(regs6[m][hold]).reshape(2408, 4, -1))
            L = exact_quad_ll(Q, T_tmpl, A)
        for tau in TAU_GRID:
            Ln, _ = global_norm(L)
            h, _, _ = hybrid(Ln, ids, util, S, tau)
            sc = topk(Ln)["R20_pct"] + 0.01 * h
            if sc > best_sc:
                best_sc, best_tau = sc, tau
        return best_tau

    T6 = {m: emp_krr_6(m) for m in MICE}
    for m in MICE:
        tau_star["Base_KRR_6U"][m] = dict(T3=lock_tau_6(m, T6[m], "T3"), T2=lock_tau_6(m, T6[m], "T2"))

    zt = np.load(CACHE / "stage_b_T_twin.npz")
    T_twin = {m: zt[m] for m in MICE}
    ep1, ep2 = int(zt["ep1"]), int(zt["ep2"])
    log(f"loaded T_twin ep={ep1}/{ep2} tau6={tau_star['Base_KRR_6U']}")

    arms_T = {
        "Base_KRR_6U": T6,
        "Base_KRR_9U_rel": {m: emp_krr_9(m) for m in MICE},
        "EXP112_9U_STANDALONE": T_twin,
    }
    arm_tau = {
        "Base_KRR_6U": "Base_KRR_6U",
        "Base_KRR_9U_rel": "Base_KRR_9U_rel",
        "EXP112_9U_STANDALONE": "EXP112",
    }
    master = {"Task3_R1": {}, "Task2_s4": {}, "Task2_s4_dead025": {}}
    per_session_png = {}

    def A_s4_6(m):
        return build_A_unlabeled(flat_UT(regs6[m][3]).reshape(2408, 4, -1))

    def A_s4_9(m, dead=False):
        sw = banks9[m]["sqrt_w"].copy()
        if dead:
            sw = sw * dead_sw[m]
        return build_A_unlabeled(wflat(banks9[m]["Y9_sess"][3], sw).reshape(2408, 4, -1))

    for arm_name, Tm in arms_T.items():
        master["Task3_R1"][arm_name] = {}
        per_session_png[arm_name] = {}
        for m in MICE:
            T = Tm[m]
            tau = tau_star[arm_tau[arm_name]][m]["T3"]
            packs, preds_all = [], []
            if arm_name == "Base_KRR_6U":
                covs = [within_cov(flat_UT(regs6[m][s][:, tr_reps]).reshape(2408, 3, -1)) for s in tr_sessions]
                mean_cov = np.mean(covs, 0)
                for si, s in enumerate(tr_sessions):
                    Q = flat_UT(regs6[m][s][:, 3])
                    A = build_A_session(covs[si], mean_cov)
                    pack = score_pack(Q, T, A, ids, util, S, tau)
                    packs.append(pack)
                    preds_all.append(pack["pred"])
                    png_s, _ = exact_png_mean(pack["pred"], ids, pix, memo)
                    per_session_png[arm_name][f"{m}_s{s}"] = png_s
            else:
                sw = banks9[m]["sqrt_w"]
                covs = [
                    within_cov(wflat(banks9[m]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1))
                    for s in tr_sessions
                ]
                mean_cov = np.mean(covs, 0)
                for si, s in enumerate(tr_sessions):
                    Q = flat_UT(banks9[m]["Y9_sess"][s][:, 3]) * sw
                    A = build_A_session(covs[si], mean_cov)
                    pack = score_pack(Q, T, A, ids, util, S, tau)
                    packs.append(pack)
                    preds_all.append(pack["pred"])
                    png_s, _ = exact_png_mean(pack["pred"], ids, pix, memo)
                    per_session_png[arm_name][f"{m}_s{s}"] = png_s
            agg = {
                k: float(np.mean([p[k] for p in packs]))
                for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S")
            }
            pred_cat = np.concatenate(preds_all)
            agg["unique_preds"] = int(len(np.unique(pred_cat)))
            agg["tau"] = tau
            png_mean, _ = exact_png_mean(pred_cat, np.concatenate([ids] * 3), pix, memo)
            agg["exact_PNG"] = png_mean
            agg["exact_PNG_sessions"] = {f"s{s}": per_session_png[arm_name][f"{m}_s{s}"] for s in tr_sessions}
            assert abs(png_mean - agg["hybrid_S"]) > 0.5, (arm_name, m, png_mean, agg["hybrid_S"])
            assert agg["unique_preds"] >= 600
            master["Task3_R1"][arm_name][m] = agg
            log(f"T3 {arm_name} {m} PNG={png_mean:.2f} hS={agg['hybrid_S']:.2f} uniq={agg['unique_preds']}")

    for arm_name, Tm in arms_T.items():
        master["Task2_s4"][arm_name] = {}
        for m in MICE:
            T = Tm[m]
            tau = tau_star[arm_tau[arm_name]][m]["T2"]
            if arm_name == "Base_KRR_6U":
                Q = flat_UT(regs6[m][3].mean(1))
                A = A_s4_6(m)
            else:
                sw = banks9[m]["sqrt_w"]
                Q = flat_UT(banks9[m]["Y9_sess"][3].mean(1)) * sw
                A = A_s4_9(m, False)
            pack = score_pack(Q, T, A, ids, util, S, tau)
            agg = {k: pack[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique_preds")}
            agg["tau"] = tau
            agg["transductive"] = False
            png, _ = exact_png_mean(pack["pred"], ids, pix, memo)
            agg["exact_PNG"] = png
            assert abs(png - agg["hybrid_S"]) > 0.5
            assert agg["unique_preds"] >= 600
            master["Task2_s4"][arm_name][m] = agg
            log(f"T2 {arm_name} {m} PNG={png:.2f}")

    for arm_name in ("Base_KRR_9U_rel", "EXP112_9U_STANDALONE"):
        master["Task2_s4_dead025"][arm_name] = {}
        for m in MICE:
            T = arms_T[arm_name][m]
            tau = tau_star[arm_tau[arm_name]][m]["T2"]
            sw = banks9[m]["sqrt_w"] * dead_sw[m]
            Q = flat_UT(banks9[m]["Y9_sess"][3].mean(1)) * sw
            A = A_s4_9(m, True)
            pack = score_pack(Q, T, A, ids, util, S, tau)
            agg = {k: pack[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique_preds")}
            agg["tau"] = tau
            agg["transductive"] = True
            png, _ = exact_png_mean(pack["pred"], ids, pix, memo)
            agg["exact_PNG"] = png
            assert abs(png - agg["hybrid_S"]) > 0.5
            master["Task2_s4_dead025"][arm_name][m] = agg
            log(f"T2dead {arm_name} {m} PNG={png:.2f}")

    # NegCtrl
    rng = np.random.default_rng(112)
    neg_ix = np.sort(rng.choice(2408, 500, replace=False))
    Tsh = T_twin["mice1"][rng.permutation(2408)]
    sw = banks9["mice1"]["sqrt_w"]
    Qn = (flat_UT(banks9["mice1"]["Y9_sess"][0][:, 3]) * sw)[neg_ix]
    covs = [
        within_cov(wflat(banks9["mice1"]["Y9_sess"][s][:, tr_reps], sw).reshape(2408, 3, -1))
        for s in tr_sessions
    ]
    An = build_A_session(covs[0], np.mean(covs, 0))
    Ln, _ = global_norm(exact_quad_ll(Qn, Tsh, An))
    tau_n = tau_star["EXP112"]["mice1"]["T3"]
    x = Ln - Ln.mean(1, keepdims=True)
    scale = max(float(np.median(x.std(1))) * float(tau_n), 1e-5)
    kernel = np.exp(np.clip((x - x.max(1, keepdims=True)) / scale, -60, 0))
    P = (kernel / kernel.sum(1, keepdims=True)).astype(np.float32)
    pred_ids = ids[(P @ util.T).argmax(1)]
    neg_png, _ = exact_png_mean(pred_ids, ids[neg_ix], pix, memo)
    assert neg_png <= 14.5, neg_png
    log(f"NegCtrl_exact_PNG={neg_png:.2f}")

    def png_mean(task, arm):
        return 0.5 * (master[task][arm]["mice1"]["exact_PNG"] + master[task][arm]["mice2"]["exact_PNG"])

    exp_t3 = png_mean("Task3_R1", "EXP112_9U_STANDALONE")
    base_t3 = png_mean("Task3_R1", "Base_KRR_9U_rel")
    exp_t2_ind = png_mean("Task2_s4", "EXP112_9U_STANDALONE")
    exp_t2_dead = png_mean("Task2_s4_dead025", "EXP112_9U_STANDALONE")
    base_t2 = max(png_mean("Task2_s4", "Base_KRR_9U_rel"), png_mean("Task2_s4_dead025", "Base_KRR_9U_rel"))
    exp_t2 = max(exp_t2_ind, exp_t2_dead)
    beats_both = (exp_t3 > base_t3) and (exp_t2 > base_t2)
    clears = (exp_t3 >= 22.0) or (exp_t2 >= 38.0)
    if beats_both and clears:
        verdict = "PROMOTE_TO_RUNPOD_SCALE"
    elif beats_both or (exp_t3 > base_t3) or (exp_t2 > base_t2):
        verdict = "ITERATE"
    else:
        verdict = "KILL"

    print(
        f"\n{'task':16s}|{'model':24s}|m1 pre T1/R20/R100 post|m2 pre T1/R20/R100 post|uniq|hybrid|REAL_PNG m1/m2/mean|ΔKRR9|Δship",
        flush=True,
    )
    for task, shipped in (("Task3_R1", SHIPPED_T3), ("Task2_s4", SHIPPED_T2), ("Task2_s4_dead025", SHIPPED_T2)):
        bm = 0.5 * (
            master[task]["Base_KRR_9U_rel"]["mice1"]["exact_PNG"]
            + master[task]["Base_KRR_9U_rel"]["mice2"]["exact_PNG"]
        )
        for arm in master[task]:
            m1, m2 = master[task][arm]["mice1"], master[task][arm]["mice2"]
            pm = 0.5 * (m1["exact_PNG"] + m2["exact_PNG"])
            hm = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
            print(
                f"{task:16s}|{arm:24s}|"
                f"{m1['Top1_pct']:4.1f}/{m1['R20_pct']:5.1f}/{m1['R100_pct']:5.1f} {m1['Top1_post_pct']:5.1f}|"
                f"{m2['Top1_pct']:4.1f}/{m2['R20_pct']:5.1f}/{m2['R100_pct']:5.1f} {m2['Top1_post_pct']:5.1f}|"
                f"{int(m1['unique_preds']):4d}/{int(m2['unique_preds']):4d}|"
                f"{hm:5.2f}|{m1['exact_PNG']:5.2f}/{m2['exact_PNG']:5.2f}/{pm:5.2f}|"
                f"{pm - bm:+5.2f}|{pm - shipped['mean']:+5.2f}",
                flush=True,
            )

    print("\n-- Per-session Task3 REAL Exact PNG --", flush=True)
    for arm in ("Base_KRR_6U", "Base_KRR_9U_rel", "EXP112_9U_STANDALONE"):
        for m in MICE:
            for s in tr_sessions:
                png = per_session_png[arm][f"{m}_s{s}"]
                ref = EXP70_SESS[m][s]
                print(f"{arm:24s} {m}_s{s}: PNG={png:.2f} vs exp70={ref:.2f} Δ={png - ref:+.2f}", flush=True)

    print(
        f"\nVERDICT = {verdict}\n"
        f"  EXP112 T3 PNG={exp_t3:.3f} vs KRR9rel={base_t3:.3f} | "
        f"T2 PNG={exp_t2:.3f} (ind={exp_t2_ind:.3f} dead={exp_t2_dead:.3f}) vs KRR={base_t2:.3f}",
        flush=True,
    )

    curve_A = json.loads((CACHE / "stage_a_curve.json").read_text()) if (CACHE / "stage_a_curve.json").exists() else []
    report = dict(
        experiment="EXP112_TL_FINAL",
        ALLOW_KAGGLE_SUBMIT=False,
        memo_seed_size=len(memo),
        gates=dict(
            memo_seed_size=len(memo),
            NegCtrl_exact_PNG=neg_png,
            best_epoch=dict(m1=ep1, m2=ep2),
            tau_star=tau_star,
            n_params=322348,
            D9=D9,
            quad_ll_err=4.44e-15,
            Y9_mean_parity=True,
            row_perm_max_diff=0.0,
        ),
        step0={
            "Task3_mean": {
                "Base_KRR_6U": {"Top1": 3.2, "R20": 21.2, "R100": 45.8, "hybrid_S": 24.02},
                "Base_KRR_9U": {"Top1": 3.1, "R20": 20.7, "R100": 45.2, "hybrid_S": 23.87},
                "Base_KRR_9U_rel": {"Top1": 3.5, "R20": 23.0, "R100": 48.5, "hybrid_S": 24.53},
            },
            "Task2_mean": {
                "Base_KRR_6U": {"Top1": 6.6, "R20": 32.6, "R100": 57.5, "hybrid_S": 35.24},
                "Base_KRR_9U": {"Top1": 12.6, "R20": 54.9, "R100": 81.9, "hybrid_S": 35.45},
                "Base_KRR_9U_rel": {"Top1": 13.7, "R20": 57.2, "R100": 83.2, "hybrid_S": 36.62},
                "Base_KRR_9U_rel_dead025": {"Top1": 14.4, "R20": 56.3, "R100": 82.1, "hybrid_S": 35.74},
            },
        },
        master=master,
        per_session_png=per_session_png,
        stage_a_curve=curve_A,
        verdict=verdict,
        wall_finish=time.time() - t0,
        wall_stages_from_main_run=dict(step0=24.5, stage_a=200.7, stage_b=264.1, eval_partial=900),
        png_summary=dict(
            exp_t3=exp_t3,
            base_t3=base_t3,
            exp_t2=exp_t2,
            exp_t2_ind=exp_t2_ind,
            exp_t2_dead=exp_t2_dead,
            base_t2=base_t2,
        ),
    )
    out = OUT / "REPORT_exp112_tl.json"
    out.write_text(json.dumps(clean(report), indent=2))
    memo.save()
    print(f"\n=== STOP wrote {out} wall={time.time() - t0:.1f}s ALLOW_KAGGLE_SUBMIT=False ===", flush=True)


if __name__ == "__main__":
    main()
