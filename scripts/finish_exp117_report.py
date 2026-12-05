#!/usr/bin/env python3
"""Finish EXP117: fill corr_DC_vs_EXP114 + conditional Exact PNG from locked Stage-A hparams."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.exp50_temporal_filters import time_bank
from scripts.run_exp117_ds_final import (
    MICE,
    OUT,
    TAU,
    apply_whiten,
    build_regimes,
    choose_landmarks,
    clean,
    exact_linear_krr,
    fit_whiten,
    make_filt,
    pca_train,
    rich_features,
    score_fn,
    score_from_L,
    seed_memo,
    spectral_nystrom_krr,
    spectral_target_B,
    y9_from_raw,
)
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import WINDOWS, reliability
from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds
from siclink.exp111_fold0_standalone.ll import (
    build_A_session,
    build_A_unlabeled,
    exact_quad_ll,
    global_norm,
    within_cov,
)
from siclink.exp114_dual_twin.poisson import add_evidence, gain_ll_numpy
from siclink.ocf_bank import eval_ocf_closed_bank

EXP114_REF = {"T3": 20.02, "T2": 34.33}
BASE_DUAL = {"T3": 20.30, "T2": 35.48}
SHIP = {"T3": 22.520, "T2": 38.982}
SEEDS_114 = (114, 115, 116, 117, 118)
N_WIN = len(WINDOWS)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}|e117f] {msg}", flush=True)


def flat_UT(Y):
    return Y.reshape(*Y.shape[:-2], -1)


def wflat(Y, sw):
    return flat_UT(Y) * sw.reshape(1, 1, -1)


def extract_regs_6u(raw_days):
    out = []
    for raw_s in raw_days:
        p = raw_s.reshape(-1, *raw_s.shape[-2:]).mean(0)
        reg, _ = time_bank(raw_s, p)
        G, R, U = raw_s.shape[:3]
        out.append(reg.reshape(G, R, U, N_WIN).astype(np.float32))
    return out


def pois_weights(regs6, sessions, reps, ker):
    means = np.mean([flat_UT(regs6[s][:, reps].mean(1)) for s in sessions], 0)
    first = np.mean([flat_UT(regs6[s][:, reps[0]]) for s in sessions], 0)
    return reliability(means, first, ker, power=0.75).astype(np.float64)


def build_exp114_assets(banks9, regs6, ker, ids, fit_sessions, fit_reps, q_rep, t2_sess):
    AS = {}
    for m in MICE:
        sw = banks9[m]["sqrt_w"]
        Y9 = banks9[m]["Y9_sess"]
        R6 = regs6[m]
        G = len(ids)
        covs = [within_cov(wflat(Y9[s][:, fit_reps], sw).reshape(G, len(fit_reps), -1)) for s in fit_sessions]
        mean_cov = np.mean(covs, 0)
        a = SimpleNamespace(m=m, sessions=list(fit_sessions))
        a.A3 = [build_A_session(covs[i], mean_cov) for i in range(len(fit_sessions))]
        a.Qq3 = [flat_UT(Y9[s][:, q_rep]) * sw for s in fit_sessions]
        a.Qp3 = [flat_UT(R6[s][:, q_rep]).astype(np.float64) for s in fit_sessions]
        gains = [flat_UT(R6[s][:, fit_reps].mean(1)).mean(0).astype(np.float64) for s in fit_sessions]
        a.gain = gains
        a.pool = np.mean(gains, 0)
        a.w6 = pois_weights(R6, fit_sessions, fit_reps, ker)
        a.n2 = 4
        a.Qq2 = flat_UT(Y9[t2_sess].mean(1)) * sw
        a.A2 = build_A_unlabeled(wflat(Y9[t2_sess], sw).reshape(G, 4, -1))
        a.Qp2 = flat_UT(R6[t2_sess].sum(1)).astype(np.float64)
        AS[m] = a
    return AS


def load_exp114_templates():
    cache = ROOT / ".cache_tmp/exp114_dual_twin"
    mu = {m: [] for m in MICE}
    rr = {m: [] for m in MICE}
    for s in SEEDS_114:
        z = np.load(cache / f"seed_{s}.npz")
        for m in MICE:
            k = "m1" if m == "mice1" else "m2"
            mu[m].append(z[f"mu_9u_{k}"])
            rr[m].append(z[f"r_6u_{k}"])
    Tq = {m: flat_UT(np.mean(mu[m], 0)).astype(np.float64) for m in MICE}
    Tp = {m: flat_UT(np.mean(rr[m], 0)).astype(np.float64) for m in MICE}
    return Tq, Tp


def exp114_L_blocks(AS, Tq, Tp, wq, task):
    """Return per-mouse list of row-centered Dual L (T3: 3 sess; T2: 1)."""
    out = {}
    for m in MICE:
        a = AS[m]
        blocks = []
        if task == "T3":
            for si in range(len(a.sessions)):
                r = np.maximum(Tp[m], 0.01) * np.clip((a.gain[si] + 1e-3) / (a.pool + 1e-3), 0.25, 4.0)[None]
                Lp = gain_ll_numpy(a.Qp3[si], r, a.w6)
                Lq = exact_quad_ll(a.Qq3[si], Tq[m], a.A3[si])
                L = add_evidence(Lp, Lq, float(wq))
                Ln, _ = global_norm(L)
                blocks.append(Ln)
        else:
            r = np.maximum(Tp[m], 0.01)
            scale = np.clip((a.Qp2.mean(0) / a.n2 + 1e-3) / (r.mean(0) + 1e-3), 0.25, 4.0)
            Lp = gain_ll_numpy(a.Qp2, r * scale[None], a.w6)
            Lq = exact_quad_ll(a.Qq2, Tq[m], a.A2)
            L = add_evidence(Lp, Lq, float(wq))
            Ln, _ = global_norm(L)
            blocks.append(Ln)
        out[m] = blocks
    return out


def corr_dc_blocks(our_blocks, ref_blocks):
    """Argmax agreement across concatenated session blocks."""
    a = np.concatenate([b.argmax(1) for b in our_blocks])
    b = np.concatenate([b.argmax(1) for b in ref_blocks])
    assert a.shape == b.shape, (a.shape, b.shape)
    return float((a == b).mean())


def exact_png_mean(pred, gt, pix, memo):
    sc = np.asarray(eval_ocf_closed_bank(pred, gt, pix, memo, n_workers=1), np.float64)
    return float(sc.mean()), sc


def main():
    t0 = time.time()
    report_path = OUT / "REPORT_exp117_ds.json"
    report = json.loads(report_path.read_text())
    lock_raw = report["gates"]["locked_hparams"]
    lock = {}
    for k, v in lock_raw.items():
        # mice1_T3_A_linear
        parts = k.split("_")
        m, task, tgt, ker = parts[0], parts[1], parts[2], parts[3]
        lock[(m, task, tgt, ker)] = v

    patch_validation_folds()
    ids_f = load_fold_ids(0)
    ids = ids_f.seen.astype(np.int64)
    ids_u = ids_f.unseen.astype(np.int64)
    assert len(ids) == 2408 and len(ids_u) == 340 and len(set(ids) & set(ids_u)) == 0

    util = np.asarray(np.load(ROOT / "runs/exp40_expected_utility/utility_f0.npy", mmap_mode="r"))
    S = np.load(ROOT / ".cache_tmp/hybrid_exact_ocf_2748.npz")["S"]
    y9z = np.load(ROOT / ".cache_tmp/exp112_aligned9u_twin/Y9_banks_f0.npz")
    zraw = np.load(ROOT / ".cache_tmp/exp103_ceiling_map/raw_f0_ids.npz")
    oof = np.load(ROOT / ".cache_tmp/exp100_sttwin5/t2_oof_f0.npz")
    assert np.array_equal(oof["ids"].astype(np.int64), ids)

    root = load_paths().official
    if not (root / "catalog.json").exists():
        root = ROOT / "data/official_dataset"
    pics = np.load(root / "train/pictures.npz")["images"]
    binpics = ((pics >= 128) * 255).astype(np.uint8)
    F = rich_features((pics >= 128).astype(np.float64))
    muA, CA = pca_train((F[ids] - F[ids].mean(0)) / (F[ids].std(0) + 1e-6), 256)
    YA_seen = ((F[ids] - F[ids].mean(0)) / (F[ids].std(0) + 1e-6) - muA) @ CA
    YA_unseen = ((F[ids_u] - F[ids].mean(0)) / (F[ids].std(0) + 1e-6) - muA) @ CA
    YB_seen = spectral_target_B(S[np.ix_(ids, ids)], 256)

    # data packs
    data = {}
    raw = {}
    for m in MICE:
        y9_sess = [y9z[f"{m}_s{s}"] for s in range(4)]
        sw = y9z[f"{m}_sqrt_w"].astype(np.float64)
        raw[m] = [zraw[f"{m}_s{i}"] for i in range(4)]
        blocks = json.loads((root / "catalog.json").read_text())["blocks"]
        cubes_u = []
        for s in range(1, 4):
            e = next(x for x in blocks if x["split"] == "train" and x["mouse"] == m and x["session"] == f"session{s}")
            full = load_block(root / e["path"], e["n_units"], windows=[(i, i + 1) for i in range(25)])
            bins = full["X"].reshape(-1, e["n_units"], 25)
            order = np.lexsort((full["ids"].astype(str), full["y"]))
            rawu = bins[order].reshape(2748, 4, e["n_units"], 25)
            cubes_u.append(rawu[ids_u].astype(np.float32))
        filt_u = make_filt(cubes_u)
        y9_u = [y9_from_raw(c, filt_u) for c in cubes_u]
        data[m] = dict(y9=y9_sess, sw=sw, y9_u=y9_u)

    regs6 = {m: extract_regs_6u(raw[m]) for m in MICE}
    banks9 = {
        m: dict(Y9_sess=data[m]["y9"], sqrt_w=data[m]["sw"], U=int(y9z[f"{m}_U"]), D=int(y9z[f"{m}_D"]))
        for m in MICE
    }
    ker = {
        k: np.load(ROOT / ".cache_tmp/exp96_native/kernel_t2_f0.npz", allow_pickle=True)[k]
        for k in ("K_tt", "K_ct", "K_inv", "lam", "HA", "HB")
    }
    sa114 = json.loads((ROOT / ".cache_tmp/exp114_dual_twin/stage_a.json").read_text())
    wq = float(sa114["w_quad_star"])
    AS114 = build_exp114_assets(banks9, regs6, ker, ids, [0, 1, 2], [0, 1, 2], q_rep=3, t2_sess=3)
    Tq114, Tp114 = load_exp114_templates()
    L114_T3 = exp114_L_blocks(AS114, Tq114, Tp114, wq, "T3")
    L114_T2 = exp114_L_blocks(AS114, Tq114, Tp114, wq, "T2")
    log(f"EXP114 Dual L rebuilt wq={wq}")

    fitB_s, fitB_r = [0, 1, 2], [0, 1, 2]
    # collect L packs + metrics for corr_DC and PNG
    packs = {"T3": {}, "T2": {}, "T1": {}}  # key -> mouse -> metrics(+Ln blocks / pred)
    for m in MICE:
        rg1, rg2 = build_regimes(data[m]["y9"], data[m]["sw"], fitB_s, fitB_r, t2_sess=3, t3_rep=3)
        Xtr1, gid1 = rg1.Xtr, rg1.gid_tr
        Xtr2, gid2 = rg2.Xtr, rg2.gid_tr
        Xu = np.concatenate(data[m]["y9_u"], 1).mean(1).reshape(340, -1) * data[m]["sw"].reshape(1, -1)
        Xfit_u = np.concatenate(
            [x.reshape(340, 4, -1).mean(1) * data[m]["sw"].reshape(1, -1) for x in data[m]["y9_u"]],
            0,
        )
        mu_u, W_u = fit_whiten(Xfit_u)
        Xu = apply_whiten(Xu, mu_u, W_u)

        for target_name, Yseen in (("A", YA_seen), ("B", YB_seen)):
            for kernel in ("linear", "poly2", "rbf"):
                p = lock[(m, "T3", target_name, kernel)]
                Ytr = Yseen[gid1]
                if kernel == "linear":
                    pred_t3 = [exact_linear_krr(Xtr1, Ytr, rg1.Xq_t3[s], p["lam"]) for s in fitB_s]
                    pred_t2 = exact_linear_krr(
                        Xtr2, Yseen[gid2], rg2.Xq_t2, lock[(m, "T2", target_name, kernel)]["lam"]
                    )
                else:
                    Lm1 = choose_landmarks(Xtr1, gid1, seed=117)
                    Lm2 = choose_landmarks(Xtr2, gid2, seed=117)
                    pred_t3 = [
                        spectral_nystrom_krr(Xtr1, Ytr, rg1.Xq_t3[s], Lm1, kernel, p["scale_g"], p["lam"])[0]
                        for s in fitB_s
                    ]
                    p2 = lock[(m, "T2", target_name, kernel)]
                    pred_t2 = spectral_nystrom_krr(
                        Xtr2, Yseen[gid2], rg2.Xq_t2, Lm2, kernel, p2["scale_g"], p2["lam"]
                    )[0]

                L3_blocks = []
                sess_packs = []
                for yp in pred_t3:
                    L = score_fn(yp, Yseen)
                    Ln = L - L.mean(1, keepdims=True)
                    L3_blocks.append(Ln)
                    sess_packs.append(score_from_L(L, TAU["T3"], ids, util, S))
                t3 = dict(
                    Top1_pct=float(np.mean([x["Top1_pct"] for x in sess_packs])),
                    R20_pct=float(np.mean([x["R20_pct"] for x in sess_packs])),
                    R100_pct=float(np.mean([x["R100_pct"] for x in sess_packs])),
                    Top1_post_pct=float(np.mean([x["Top1_post_pct"] for x in sess_packs])),
                    hybrid_S=float(np.mean([x["hybrid_S"] for x in sess_packs])),
                    unique=float(np.mean([x["unique"] for x in sess_packs])),
                    Ln_blocks=L3_blocks,
                    pred_ids=np.concatenate([x["pred"] for x in sess_packs]),  # 3*2408
                    gt_ids=np.tile(ids, 3),
                )
                L2 = score_fn(pred_t2, Yseen)
                Ln2 = L2 - L2.mean(1, keepdims=True)
                s2 = score_from_L(L2, TAU["T2"], ids, util, S)
                t2 = {
                    k: s2[k]
                    for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique")
                }
                t2["Ln_blocks"] = [Ln2]
                t2["pred_ids"] = s2["pred"]
                t2["gt_ids"] = ids

                key = (target_name, kernel)
                packs["T3"].setdefault(key, {})[m] = t3
                packs["T2"].setdefault(key, {})[m] = t2

                if target_name == "A":
                    if kernel == "linear":
                        pred_u = exact_linear_krr(
                            Xtr2, Yseen[gid2], Xu, lock[(m, "T2", target_name, kernel)]["lam"]
                        )
                    else:
                        p2 = lock[(m, "T2", target_name, kernel)]
                        Lm2 = choose_landmarks(Xtr2, gid2, seed=117)
                        pred_u = spectral_nystrom_krr(
                            Xtr2, Yseen[gid2], Xu, Lm2, kernel, p2["scale_g"], p2["lam"]
                        )[0]
                    su = score_from_L(score_fn(pred_u, YA_unseen), TAU["T1"], ids_u, util, S, task1=True)
                    packs["T1"].setdefault((kernel,), {})[m] = {
                        k: su[k] for k in ("Top1_pct", "R20_pct", "R100_pct", "Top1_post_pct", "hybrid_S", "unique")
                    }
        log(f"Stage-B recompute done {m}")

    # corr_DC vs EXP114 Dual
    corr = {"T3": {}, "T2": {}}
    for task, Lref in (("T3", L114_T3), ("T2", L114_T2)):
        for key, d in packs[task].items():
            vals = []
            for m in MICE:
                vals.append(corr_dc_blocks(d[m]["Ln_blocks"], Lref[m]))
            corr[task][key] = float(np.mean(vals))
            log(f"corr_DC {task} {key}={corr[task][key]:.4f}")

    # linear refs
    linear_ref = {
        "T3": {t: 0.5 * (packs["T3"][(t, "linear")]["mice1"]["hybrid_S"] + packs["T3"][(t, "linear")]["mice2"]["hybrid_S"]) for t in "AB"},
        "T2": {t: 0.5 * (packs["T2"][(t, "linear")]["mice1"]["hybrid_S"] + packs["T2"][(t, "linear")]["mice2"]["hybrid_S"]) for t in "AB"},
        "T1": {
            "A": 0.5
            * (packs["T1"][("linear",)]["mice1"]["hybrid_S"] + packs["T1"][("linear",)]["mice2"]["hybrid_S"])
        },
    }

    # conditional Exact PNG — winner per task if Δ>=+0.3 or threshold
    memo = seed_memo(binpics)
    png_rows = []
    for task, thr in (("T3", 24.5), ("T2", 36.0)):
        best_key, best_h = None, -1e9
        for key, d in packs[task].items():
            mh = 0.5 * (d["mice1"]["hybrid_S"] + d["mice2"]["hybrid_S"])
            if mh > best_h:
                best_h, best_key = mh, key
        lin_h = linear_ref[task][best_key[0]]
        delta = best_h - lin_h
        trigger = (delta >= 0.3) or (best_h >= thr)
        log(f"PNG gate {task}: winner={best_key} hS={best_h:.3f} Δlin={delta:+.3f} trigger={trigger}")
        if not trigger:
            continue
        row = dict(task=task, target=best_key[0], kernel=best_key[1], hybrid_mean=best_h, delta_vs_linear=delta)
        png_m = {}
        for m in MICE:
            d = packs[task][best_key][m]
            png, sc = exact_png_mean(d["pred_ids"], d["gt_ids"], binpics, memo)
            png_m[m] = png
            # NegCtrl: 500-query shuffled bank preds vs true gt subset
            rng = np.random.default_rng(117)
            nq = min(500, len(d["gt_ids"]))
            ix = rng.choice(len(d["gt_ids"]), nq, replace=False)
            shuf = d["pred_ids"].copy()
            shuf[ix] = d["pred_ids"][rng.permutation(ix)]
            # proper NegCtrl: permute prediction ids randomly for those queries
            shuf2 = d["pred_ids"].copy()
            shuf2[ix] = ids[rng.integers(0, len(ids), size=nq)]
            neg, _ = exact_png_mean(shuf2[ix], d["gt_ids"][ix], binpics, memo)
            row[f"NegCtrl_PNG_{m}"] = neg
            assert neg <= 14.5, (task, m, neg)
            diff = abs(png - d["hybrid_S"])
            # contract: Exact PNG must not silently equal hybrid proxy
            assert diff > 0.5, (task, m, png, d["hybrid_S"], diff)
            row[f"exact_PNG_{m}"] = png
            row[f"hybrid_{m}"] = d["hybrid_S"]
            row[f"|PNG-hS|_{m}"] = diff
        row["exact_PNG_mean"] = 0.5 * (png_m["mice1"] + png_m["mice2"])
        row["NegCtrl_PNG_mean"] = 0.5 * (row["NegCtrl_PNG_mice1"] + row["NegCtrl_PNG_mice2"])
        row["vs_EXP114"] = row["exact_PNG_mean"] - EXP114_REF[task]
        row["vs_Base_KRR_Dual"] = row["exact_PNG_mean"] - BASE_DUAL[task]
        row["vs_shipped"] = row["exact_PNG_mean"] - SHIP[task]
        png_rows.append(row)
        log(f"PNG {task}: exact={row['exact_PNG_mean']:.3f} NegCtrl={row['NegCtrl_PNG_mean']:.2f}")
    memo.save()

    # rebuild task_rows without heavy arrays
    def slim(task):
        out = {}
        for key, d in packs[task].items():
            out[str(key)] = {
                m: {k: v for k, v in d[m].items() if k not in ("Ln_blocks", "pred_ids", "gt_ids")}
                for m in MICE
            }
        return out

    report["task_rows"] = dict(T3=slim("T3"), T2=slim("T2"), T1=slim("T1"))
    report["corr_DC_vs_EXP114"] = {
        "T3": {str(k): v for k, v in corr["T3"].items()},
        "T2": {str(k): v for k, v in corr["T2"].items()},
    }
    report["png_rows"] = png_rows
    report["finish_wall"] = time.time() - t0
    report["wall_total"] = float(report.get("wall", 0)) + report["finish_wall"]

    # verdict unchanged unless nonlinear still wins
    best_nonlin = max(
        [
            0.5 * (d["mice1"]["hybrid_S"] + d["mice2"]["hybrid_S"])
            for k, d in packs["T2"].items()
            if k[1] != "linear"
        ]
        + [0.0]
    )
    lin_t2 = max(linear_ref["T2"].values())
    if best_nonlin > lin_t2 + 0.3:
        verdict = "NONLINEAR_SPIKE_KERNEL_LIVE"
    elif best_nonlin >= lin_t2 - 1e-6:
        verdict = "LINEAR_INVERSE_ONLY"
    else:
        verdict = "KILL"
    report["verdict"] = verdict
    report_path.write_text(json.dumps(clean(report), indent=2))

    # ─── Required print ───
    g = report["gates"]
    print("=== Pre-Run Gates ===", flush=True)
    print(
        f"nystrom_exact_err={g['nystrom_exact_err']:.3e} poly2_nonlinearity={g['poly2_nonlinearity']} "
        f"disjoint={g['disjoint']} row_perm={g['row_perm']:.3e} NegCtrl_hS={g['NegCtrl_hS']:.2f} "
        f"ranks={g['retained_nystrom_rank']}",
        flush=True,
    )
    print("locked (lam*, scale_g*):", {k: {"lam": v["lam"], "scale_g": v["scale_g"]} for k, v in list(lock_raw.items())[:8]}, flush=True)

    print("\n=== Table 1: Task3/Task2 standalone ===", flush=True)
    print(
        "task | target | kernel | m1 pre(T1/R20/R100) postT1 | m2 pre(T1/R20/R100) postT1 | mean_hS | Δ_vs_Linear | corr_DC_vs_EXP114",
        flush=True,
    )
    for task in ("T3", "T2"):
        for tgt in ("A", "B"):
            for ker in ("linear", "poly2", "rbf"):
                key = (tgt, ker)
                d = packs[task][key]
                m1, m2 = d["mice1"], d["mice2"]
                mean_h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
                delta = mean_h - linear_ref[task][tgt]
                cdc = corr[task][key]
                print(
                    f"{task} | {tgt} | {ker} | "
                    f"{m1['Top1_pct']:.1f}/{m1['R20_pct']:.1f}/{m1['R100_pct']:.1f} {m1['Top1_post_pct']:.1f} | "
                    f"{m2['Top1_pct']:.1f}/{m2['R20_pct']:.1f}/{m2['R100_pct']:.1f} {m2['Top1_post_pct']:.1f} | "
                    f"{mean_h:.3f} | {delta:+.3f} | {cdc:.4f}",
                    flush=True,
                )

    print("\n=== Table 2: Task1 unseen340 (Target_A) ===", flush=True)
    print("kernel | m1 T1/R20/R100/hS | m2 T1/R20/R100/hS | mean_hS | Δ_vs_Linear", flush=True)
    for ker in ("linear", "poly2", "rbf"):
        d = packs["T1"][(ker,)]
        m1, m2 = d["mice1"], d["mice2"]
        mean_h = 0.5 * (m1["hybrid_S"] + m2["hybrid_S"])
        delta = mean_h - linear_ref["T1"]["A"]
        print(
            f"{ker} | {m1['Top1_pct']:.1f}/{m1['R20_pct']:.1f}/{m1['R100_pct']:.1f}/{m1['hybrid_S']:.2f} | "
            f"{m2['Top1_pct']:.1f}/{m2['R20_pct']:.1f}/{m2['R100_pct']:.1f}/{m2['hybrid_S']:.2f} | "
            f"{mean_h:.3f} | {delta:+.3f}",
            flush=True,
        )

    print("\n=== Conditional REAL Exact PNG ===", flush=True)
    if not png_rows:
        print("(not triggered)", flush=True)
    for r in png_rows:
        print(
            f"{r['task']} winner={r['target']}/{r['kernel']} hybrid={r['hybrid_mean']:.3f} "
            f"exact_PNG={r['exact_PNG_mean']:.3f} NegCtrl={r['NegCtrl_PNG_mean']:.2f} | "
            f"vs EXP114_Dual({EXP114_REF[r['task']]:.2f}) {r['vs_EXP114']:+.3f} | "
            f"vs Base_KRR_Dual({BASE_DUAL[r['task']]:.2f}) {r['vs_Base_KRR_Dual']:+.3f} | "
            f"vs shipped({SHIP[r['task']]:.3f}) {r['vs_shipped']:+.3f}",
            flush=True,
        )

    print(f"\nwall_stageAB={report.get('wall', 0):.1f}s finish={report['finish_wall']:.1f}s total={report['wall_total']:.1f}s", flush=True)
    print(f"VERDICT = {verdict}", flush=True)
    print("ALLOW_KAGGLE_SUBMIT=False", flush=True)
    print(f"wrote {report_path}", flush=True)


if __name__ == "__main__":
    main()
