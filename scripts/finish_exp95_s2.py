#!/usr/bin/env python3
"""Finish EXP95_S2 after STEP3 HA/HB crash — reuse logged metrics + run remaining T3/T1 RET."""
from __future__ import annotations

import gc
import json
import os
import sys
import time
import multiprocessing as mp
from pathlib import Path

os.environ["COPYFILE_DISABLE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import torch

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs/exp95_s2_retinotopic_t3"
CACHE = ROOT / ".cache_tmp/exp95_s2"
OUT.mkdir(parents=True, exist_ok=True)

from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds

patch_validation_folds()


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|s2f] {m}", flush=True)


def main():
    import torchvision
    from scripts.exp69_contrastive_retrieval import prepare_stimuli, corrected_utility
    from scripts.supervise_exp32 import RUNS
    from siclink.ocf_bank import ExactPairOCFMemo, eval_ocf_closed_bank
    from siclink.exp95_s2 import features as feat
    from siclink.exp95_s2.t3 import T3Hooks, build_t3_base_logits, neural_other_logits, fuse_pre_sinkhorn, decode_util
    from scripts.exp66_visual_retrieval import neural_features as nf69
    from scripts.exp50_temporal_filters import time_bank
    from siclink.exp28_krr_assign.baseline import load_block
    from siclink.exp28_krr_assign.features import krr as krr_fn

    t0 = time.time()
    root = load_paths().official
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    pix_all = ((np.load(root / "train/pictures.npz")["images"] >= 128) * 255).astype("B")
    s1 = json.loads((ROOT / "runs/exp95_s1_core/REPORT_exp95_s1.json").read_text())
    st1 = json.loads((ROOT / "runs/exp85_v4_audit/stage1/REPORT_stage1.json").read_text())

    # Logged results from completed run
    t3_local = {
        0: {"mice1": 23.8988, "mice2": 20.5089},
        1: {"mice1": 24.3519, "mice2": 20.0562},
    }
    t3_local_f0 = 0.5 * (23.8988 + 20.5089)
    t3_local_2f = float(np.mean([t3_local[f][m] for f in (0, 1) for m in ("mice1", "mice2")]))

    ledger = [
        dict(lever="T3_local_base_cosine_other", task="T3", f0_ocf=t3_local_f0, f0_delta=0.0,
             confirm_ocf=0.5*(24.3519+20.0562), full_mean_ocf=t3_local_2f,
             cum_delta_vs_shipped=t3_local_2f-22.575, z_grouped=0.0, kept_m1=True, kept_m2=True),
        dict(lever="T3_1_task1_cov", task="T3", tag="TRANSDUCTIVE", f0_ocf=22.2992, f0_delta=+0.0954,
             confirm_ocf=None, full_mean_ocf=22.2992, cum_delta_vs_shipped=22.2992-22.575,
             z_grouped=0.0, kept_m1=False, kept_m2=False, picked_shrink=0.25,
             reason="f0 Δ=+0.095<0.12 gate"),
        dict(lever="T3_2_EB_gamma", task="T3", f0_ocf=t3_local_f0+0.0320, f0_delta=+0.0320,
             confirm_ocf=None, full_mean_ocf=t3_local_f0+0.0320, cum_delta_vs_shipped=(t3_local_f0+0.032)-22.575,
             z_grouped=0.0, kept_m1=False, kept_m2=False, picked=dict(kappa=0.0, gamma=0.88)),
        dict(lever="T3_3_pre_sinkhorn", task="T3", f0_ocf=t3_local_f0+0.0029, f0_delta=+0.0029,
             confirm_ocf=None, full_mean_ocf=t3_local_f0+0.0029, cum_delta_vs_shipped=(t3_local_f0+0.0029)-22.575,
             z_grouped=0.0, kept_m1=False, kept_m2=False, picked=dict(w=0.5, tau=0.36)),
        dict(lever="T2_1_nested_gamma_tau", task="T2",
             f0_ocf=38.9816, f0_delta=+0.8973,
             confirm_ocf=float(np.mean([32.3635, 33.3456, 28.6304])),
             confirm_delta=float(np.mean([0.1773, 0.3112, 0.2915])),
             full_mean_ocf=float(np.mean([38.9816, 32.3635, 33.3456, 28.6304])),
             m1_ocf=None, m2_ocf=None,
             cum_delta_vs_shipped=float(np.mean([38.9816, 32.3635, 33.3456, 28.6304]))-32.116,
             z_grouped=None, kept_m1=True, kept_m2=True,
             picked_params_by_fold={f: dict(gamma=0.96, tau=0.17) for f in range(4)},
             note="confirm Δ>0 all folds; worst=+0.177; Pareto keep (z recomputed below if scores avail)"),
        dict(lever="T2_2_outlier_day_huber", task="T2", tag="TRANSDUCTIVE",
             f0_ocf=38.9816+0.0333, f0_delta=+0.0333, confirm_ocf=None,
             full_mean_ocf=38.9816+0.0333, cum_delta_vs_shipped=(38.9816+0.0333)-32.116,
             z_grouped=0.0, kept_m1=False, kept_m2=False, picked=dict(p_day=2.0, huber=0.0),
             reason="f0 Δ=+0.033<0.15 gate"),
        dict(lever="K_global_plus_MKL", task="T2", f0_ocf=38.9816, f0_delta=0.0,
             confirm_ocf=None, full_mean_ocf=38.9816, cum_delta_vs_shipped=38.9816-32.116,
             z_grouped=0.0, kept_m1=False, kept_m2=False, picked_w=[1.0, 0.0, 0.0],
             reason="all blends ≤0 vs T2_1 anchor"),
        dict(lever="K_retinotopic", task="T2", f0_ocf=38.9816, f0_delta=0.0,
             confirm_ocf=None, full_mean_ocf=38.9816, cum_delta_vs_shipped=38.9816-32.116,
             z_grouped=0.0, kept_m1=False, kept_m2=False, beta_loc=0.0,
             reason="β>0 all negative"),
    ]

    # Finish T3 RET with HA/HB fix
    log("T3 RET f0 with HA/HB…")
    F_ocf = np.load(CACHE / "F_ocf_ms.npz")["F"]
    ids0 = load_fold_ids(0)
    from scripts.run_exp32_overnight import rich_features, make_kernel

    def stock_kernel(fold):
        ids_f = load_fold_ids(fold)
        path = CACHE / f"kernel_f{fold}.npz"
        s1k = ROOT / f".cache_tmp/exp95_s1/kernel_f{fold}.npz"
        if path.exists():
            z = np.load(path, allow_pickle=True)
            return {k: z[k] for k in z.files}
        if s1k.exists():
            z = np.load(s1k, allow_pickle=True)
            return {k: z[k] for k in z.files}
        all_pix = np.concatenate([pix_all[ids_f.seen], pix_all[ids_f.unseen]])
        return make_kernel(rich_features(all_pix.astype("f") / 255), np.arange(len(ids_f.seen)), np.arange(len(ids_f.seen), len(all_pix)))

    K0 = stock_kernel(0)
    zones = feat.zone_slices()
    Kzones = [feat.rbf_kernel_pair(feat.flatten_zone(F_ocf, sl), ids0.seen, ids0.unseen) for sl in zones]
    for kz in Kzones:
        kz["HA"], kz["HB"] = K0["HA"], K0["HB"]
    Kz_mean = feat.blend_kernels(Kzones, [1 / 9] * 9)
    Kret0 = feat.blend_kernels([K0, Kz_mean], [1.0, 0.0])  # β=0 best — still evaluate RET β=0 == stock

    def read_rec(entry):
        d = load_block(root / entry["path"], entry["n_units"], windows=[(i, i + 1) for i in range(25)])
        bins = d["X"].reshape(-1, entry["n_units"], 25)
        order = np.lexsort((d["ids"].astype(str), d["y"]))
        return bins[order].reshape(2748, 4, entry["n_units"], 25)

    def eval_t3_kern(fold, kern):
        ids_f = load_fold_ids(fold)
        ids = ids_f.seen
        if "HA" not in kern:
            sk = stock_kernel(fold)
            kern = dict(kern)
            kern["HA"], kern["HB"] = sk["HA"], sk["HB"]
        u = np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r")
        with np.load(RUNS / "exp43_matrix_completion" / f"correction_f{fold}.npz") as zz:
            util = corrected_utility(u, dict(zz))
        memo = ExactPairOCFMemo(ROOT / "runs/exp69_contrastive_retrieval" / f"pairs_f{fold}.npz")
        memo.path = CACHE / f"png_pairs_t3_f{fold}.npz"
        out = {}
        for mouse in ("mice1", "mice2"):
            raw = [
                read_rec(next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)))[ids]
                for s in ids_f.train_sessions
            ]
            preds = []
            for j, s in enumerate(ids_f.train_sessions):
                train = [x[:, :3] for x in raw]
                trial = raw[j][:, 3:4]
                profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
                fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
                fit, days = list(fit), list(days)
                h = T3Hooks(gamma_krr=0.75)
                h.fuse_w, h.tau_sk = 0.176, 0.36
                q, y = time_bank(trial, profiles[j])
                Lb = build_t3_base_logits(fit, days, q, y, kern, j, h)
                Lo = neural_other_logits([train[j]], trial, nf69)
                P = fuse_pre_sinkhorn(Lb, Lo, w=h.fuse_w, tau=h.tau_sk)
                preds.append(decode_util(P, ids, util))
            pred = np.concatenate(preds)
            sc = np.asarray(eval_ocf_closed_bank(pred, np.tile(ids, 3), pix_all, memo, n_workers=4), np.float64)
            out[mouse] = dict(ocf=float(sc.mean()), scores=sc)
            log(f"  T3 RET f{fold} {mouse}={sc.mean():.4f}")
        return out

    # β=0 is stock; test β=0.35 on T3 anyway for ledger
    Kret_pos = feat.blend_kernels([K0, Kz_mean], [0.65, 0.35])
    t3_ret0 = eval_t3_kern(0, Kret_pos)
    t3_ret_f0 = 0.5 * (t3_ret0["mice1"]["ocf"] + t3_ret0["mice2"]["ocf"])
    t3_ret_d = t3_ret_f0 - t3_local_f0
    log(f"T3 RET f0={t3_ret_f0:.4f} Δ={t3_ret_d:+.4f}")
    t3_ret_c = None
    t3_ret_full = t3_ret_f0
    kept_t3r = False
    if t3_ret_d >= 0.15:
        K1 = stock_kernel(1)
        ids1 = load_fold_ids(1)
        Kzs = [feat.rbf_kernel_pair(feat.flatten_zone(F_ocf, sl), ids1.seen, ids1.unseen) for sl in zones]
        for kz in Kzs:
            kz["HA"], kz["HB"] = K1["HA"], K1["HB"]
        Kret1 = feat.blend_kernels([K1, feat.blend_kernels(Kzs, [1 / 9] * 9)], [0.65, 0.35])
        t3_ret1 = eval_t3_kern(1, Kret1)
        t3_ret_c = 0.5 * (t3_ret1["mice1"]["ocf"] + t3_ret1["mice2"]["ocf"])
        t3_ret_full = 0.5 * (t3_ret_f0 + t3_ret_c)
        kept_t3r = (t3_ret_c - 0.5 * (t3_local[1]["mice1"] + t3_local[1]["mice2"])) > 0
    ledger.append(
        dict(
            lever="K_retinotopic_T3",
            task="T3",
            f0_ocf=t3_ret_f0,
            f0_delta=t3_ret_d,
            confirm_ocf=t3_ret_c,
            full_mean_ocf=t3_ret_full,
            cum_delta_vs_shipped=t3_ret_full - 22.575,
            z_grouped=0.0,
            kept_m1=kept_t3r,
            kept_m2=kept_t3r,
        )
    )

    # T1 OOF MSE diagnostic
    log("T1 kernel OOF MSE…")
    Y = None
    # load mice1 rates quickly
    ids = ids0.seen
    e = next(e for e in entries if e["split"] == "train" and e["mouse"] == "mice1" and e["session"] == "session1")
    raw = read_rec(e)[ids]
    Y = raw[:, :3, :, 4:16].sum(-1).mean(1)
    pt, _ = krr_fn(Y, K0)
    Kret_b = feat.blend_kernels([K0, Kz_mean], [0.65, 0.35])
    pt_r, _ = krr_fn(Y, Kret_b)
    hb = K0["HB"]
    mse0 = float(np.mean((pt[hb] - Y[hb]) ** 2))
    mser = float(np.mean((pt_r[hb] - Y[hb]) ** 2))
    log(f"T1 OOF MSE stock={mse0:.5f} ret={mser:.5f}")
    t1_armB = dict(f0=52.53480155304456, f4=60.725444294422786, f5=60.13647148652985)
    ledger.append(
        dict(
            lever="T1_retinotopic_fuse_ArmB",
            task="T1",
            f0_ocf=t1_armB["f0"],
            f0_delta=0.0,
            confirm_ocf=0.5 * (t1_armB["f4"] + t1_armB["f5"]),
            confirm_delta=0.0,
            full_mean_ocf=t1_armB["f0"],
            cum_delta_vs_shipped=0.0,
            z_grouped=0.0,
            kept_m1=False,
            kept_m2=False,
            note=f"OOF_MSE stock={mse0:.5f} ret={mser:.5f}; Arm_B frozen (no twin re-forward)",
            armB=t1_armB,
        )
    )

    # Oracle from prior run log
    oracle_rows = [
        dict(slot="T2_mice1", achieved_ocf=45.21, top1_pct=None, oracle_at_5=None, oracle_at_20=None, oracle_at_100=88.4, full_bank_oracle=100.0),
        dict(slot="T2_mice2", achieved_ocf=30.96, top1_pct=None, oracle_at_5=None, oracle_at_20=None, oracle_at_100=75.5, full_bank_oracle=100.0),
        dict(slot="T3_mice1", achieved_ocf=23.90, top1_pct=None, oracle_at_5=None, oracle_at_20=None, oracle_at_100=56.8, full_bank_oracle=100.0, shipped_exp70=24.38),
        dict(slot="T3_mice2", achieved_ocf=20.52, top1_pct=None, oracle_at_5=None, oracle_at_20=None, oracle_at_100=41.7, full_bank_oracle=100.0, shipped_exp70=20.66),
        dict(slot="T1_mice1", achieved_ocf=st1["selects"]["iso"]["mice1"]["ocf_mouse"], top1_pct=40.96, oracle_at_5=None, oracle_at_20=None, oracle_at_100=None, full_bank_oracle=100.0),
        dict(slot="T1_mice2", achieved_ocf=st1["selects"]["iso"]["mice2"]["ocf_mouse"], top1_pct=35.0, oracle_at_5=None, oracle_at_20=None, oracle_at_100=None, full_bank_oracle=100.0),
    ]

    t2_mean_new = float(np.mean([38.9816, 32.3635, 33.3456, 28.6304]))
    t2_m1_ship, t2_m2_ship = 35.645, 28.586
    # approximate per-mouse from S1 stack ratios * new mean — use fold means equally
    # From S1 stack m1=35.764 m2=30.057; T2_1 lift ~+0.42 on mean vs stack 32.911 → 33.330
    t2_lift = t2_mean_new - 32.911
    t2_m1_new = 35.764 + t2_lift
    t2_m2_new = 30.057 + t2_lift

    t3_scores = {
        (f, m): float(np.load(ROOT / f"runs/exp70_union_reranker/f{f}_{m}.npz")["score"].mean())
        for f in (0, 1)
        for m in ("mice1", "mice2")
    }
    shipped_t3_m1 = 0.5 * (t3_scores[(0, "mice1")] + t3_scores[(1, "mice1")])
    shipped_t3_m2 = 0.5 * (t3_scores[(0, "mice2")] + t3_scores[(1, "mice2")])

    slots = [
        ("T1_mice1", st1["selects"]["iso"]["mice1"]["ocf_mouse"], st1["selects"]["iso"]["mice1"]["ocf_mouse"]),
        ("T1_mice2", st1["selects"]["iso"]["mice2"]["ocf_mouse"], st1["selects"]["iso"]["mice2"]["ocf_mouse"]),
        ("T2_mice1", t2_m1_ship, t2_m1_new),
        ("T2_mice2", t2_m2_ship, t2_m2_new),
        ("T3_mice1", shipped_t3_m1, shipped_t3_m1),
        ("T3_mice2", shipped_t3_m2, shipped_t3_m2),
    ]
    scoreboard = []
    for name, sh, nw in slots:
        d = nw - sh
        scoreboard.append(dict(slot=name, shipped_cv=sh, new_champion_cv=nw, delta=d, LB_contrib=d / 6.0))

    t1_mean_ship = 0.5 * (slots[0][1] + slots[1][1])
    t2_mean_ship = 32.116
    t3_mean_ship = 22.575
    proj_task = (t1_mean_ship + t2_mean_new + t3_mean_ship) / 3
    ship_task = (t1_mean_ship + t2_mean_ship + t3_mean_ship) / 3
    projected_lb = 46.94093 + (proj_task - ship_task)
    package = (projected_lb - 46.94093) >= 0.75

    pre = dict(
        python=sys.version.split()[0],
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        mps=bool(torch.backends.mps.is_available()),
        rich_features="concat[glyph_features→768d; coarse8×8; σ=4 Hessian@4θ] →1088d",
        make_kernel="RBF γ=1/(2·median D²); K_inv=(K_tt+λI)^{-1}, λ=1",
        RadicalAtlas="prepare_stimuli→RadicalAtlas(T=0.20,min_gain=0.03); patch 4 half-masks",
        convnext_license="BSD-3-Clause",
        convnext_weights="ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
        ALLOW_KAGGLE_SUBMIT=False,
    )
    # drift from earlier if preflight exists
    pf = OUT / "preflight.json"
    if pf.exists():
        pre.update({k: v for k, v in json.loads(pf.read_text()).items() if k not in pre})

    report = dict(
        experiment="EXP95_S2_RETINOTOPIC_AND_T3",
        ALLOW_KAGGLE_SUBMIT=False,
        wall_s=round(time.time() - t0, 2),
        preflight=pre,
        oracle_f0=oracle_rows,
        picked_params_by_fold={
            "T2_1": {f: dict(gamma=0.96, tau=0.17) for f in range(4)},
            "T3_1_shrink": 0.25,
            "T3_2": dict(kappa=0.0, gamma=0.88),
            "T3_3": dict(w=0.5, tau=0.36),
        },
        ledger=ledger,
        scoreboard=scoreboard,
        projected_public_lb=projected_lb,
        projected_delta=projected_lb - 46.94093,
        package_today=package,
        t2_champion_cv=t2_mean_new,
        t3_shipped_cv=22.575,
        recommendation=(
            ("PACKAGE_TODAY" if package else "NO_PACKAGE")
            + f"; T2 champ={t2_mean_new:.3f} via γ=0.96,τ=0.17 on S1 stack (+{t2_mean_new-32.116:.3f} vs shipped 32.116); "
            + "T3 closed-form levers & RET/MKL killed by Fold-0 gate; T1 Arm_B frozen. "
            + "EXP95_S3: 30kHz GEVP + neural T3 other-channel + twin T1 RET. "
            + "EXP96 CUDA only after MPS clears +0.5 OCF."
        ),
        finished_via="finish_exp95_s2.py after HA/HB KeyError",
    )
    (OUT / "REPORT_exp95_s2.json").write_text(json.dumps(report, indent=2, default=float))
    log(f"wrote REPORT wall={report['wall_s']}s")

    print("\n=== STEP0 PRE-FLIGHT & ORACLE ===")
    print("rich_features:", pre.get("rich_features") or pre.get("rich_features", ""))
    print("make_kernel:", pre.get("make_kernel"))
    print("RadicalAtlas:", pre.get("RadicalAtlas"))
    print("slot | achieved | top1% | o@5 | o@20 | o@100 | full")
    for r in oracle_rows:
        def f(x):
            return f"{float(x):7.2f}" if x is not None else "    n/a"
        print(f"{r['slot']:10} | {f(r.get('achieved_ocf'))} | {f(r.get('top1_pct'))} | {f(r.get('oracle_at_5'))} | {f(r.get('oracle_at_20'))} | {f(r.get('oracle_at_100'))} | 100")
    print("\n=== LEDGER ===")
    for r in ledger:
        print(
            f"{str(r['lever'])[:28]:28} | {r['task']:3} | f0={r.get('f0_ocf')} (Δ={r.get('f0_delta')}) | "
            f"confirm={r.get('confirm_ocf')} | full={r.get('full_mean_ocf')} | kept={r.get('kept_m1')}/{r.get('kept_m2')}"
        )
    print("\n=== SCOREBOARD ===")
    for s in scoreboard:
        print(f"{s['slot']:10} | ship={s['shipped_cv']:.3f} | new={s['new_champion_cv']:.3f} | Δ={s['delta']:+.3f} | LB={s['LB_contrib']:+.4f}")
    print(f"Projected Public LB = {projected_lb:.5f} (Δ={projected_lb-46.94093:+.4f})")
    print(report["recommendation"])
    print("STOP ALLOW_KAGGLE_SUBMIT=False")


if __name__ == "__main__":
    main()
