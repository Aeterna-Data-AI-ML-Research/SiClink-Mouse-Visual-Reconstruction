#!/usr/bin/env python3
"""EXP122 Stage-3 multi-fold gate (Task 2, 4 leave-one-day-out folds, REAL exact PNG). Writes STAGE3_T2.json.

package_allowed is True ONLY IF: all 4 folds ran with passing negative controls, >= 3/4 folds positive, pooled
glyph-grouped z >= 3.0, no mouse-fold cell collapses the 4-fold per-mouse mean below -0.15, AND the equal-mean
leaderboard contribution (ΔT1 + ΔT2 + ΔT3)/3 >= +0.50 with ΔT1 = ΔT3 = 0 (untouched tasks)."""
from __future__ import annotations

import json
import os
import sys

os.environ["COPYFILE_DISABLE"] = "1"
sys.path.insert(0, "/Volumes/pics/kaggle/SiClink/Untitled")
os.chdir("/Volumes/pics/kaggle/SiClink/Untitled")

import numpy as np

from siclink.exp121_core.common import MASTER, MICE, ROOT, RUNS, clean, exact_png, fold_ctx, make_memo
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
EPOCH_GRID = (5, 10, 20, 30, 45, 60)
GAMMAS = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
TAUS = (0.12, 0.17, 0.24, 0.34)
SHIPPED_4F = 33.330
DAY = {0: "s4", 1: "s3", 2: "s2", 3: "s1"}
VARIANT = os.environ.get("VARIANT", "")  # "" = EXP122 (pre-specified), "B" = EXP122B (post-hoc LDA-fusion extension)
assert VARIANT in ("", "B")
ARM = "T2_1_boosted_lda" if VARIANT == "B" else "T2_1_boosted"
REPORT = "REPORT_B_f{}.json" if VARIANT == "B" else "REPORT_f{}.json"
PRED_DIR = ".cache_tmp/exp122b_lda_fusion/f{}" if VARIANT == "B" else ".cache_tmp/exp122_t2_crossday/f{}"
MEMO = "t2_f{}_run2b" if VARIANT == "B" else "t2_f{}_run2"
G2 = (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)


def snap(vals, grid, logspace=False):
    """Median of the per-fold locks snapped to the nearest grid value (ties → the smaller / more conservative one)."""
    f = np.log if logspace else (lambda x: x)
    med = float(np.median([f(max(v, 1e-9)) for v in vals]))
    return min(grid, key=lambda g: (round(abs(f(max(g, 1e-9)) - med), 9), g))


def main():
    pre = json.loads((RUNS / "exp96_session_native/REPORT_exp96.json").read_text())["preflight"]["T2_1"]
    assert abs(pre["mean_4f"] - SHIPPED_4F) < 1e-3
    folds, a_rows, b_rows, gl = {}, [], [], []
    for f in range(4):
        r = json.loads((RUNS / "exp122_t2_crossday" / REPORT.format(f)).read_text())  # crashes loudly if a fold is missing
        ctx = fold_ctx(f)
        ids, pix = ctx["ids"], ctx["pix"]
        memo = make_memo(MEMO.format(f), [MASTER / f"memo_t2_f{f}.npz"])
        cdir = ROOT / PRED_DIR.format(f)
        for m, k in zip(MICE, ("m1", "m2")):
            sa = exact_png(ids[np.load(cdir / f"pred_T2_1_anchor_alpha0_{m}.npy")], ids, pix, memo)
            sb = exact_png(ids[np.load(cdir / f"pred_{ARM}_{m}.npy")], ids, pix, memo)
            assert abs(sa.mean() - r["exact"]["T2_1_anchor_alpha0"][k]) < 1e-9 and abs(sb.mean() - r["exact"][ARM][k]) < 1e-9
            a_rows.append(sa)
            b_rows.append(sb)
            gl.append(ids)
        d = r["delta"]["boosted_vs_T2_1"]
        folds[f"f{f}_{DAY[f]}"] = dict(
            heldout=r["heldout"], T2_1=r["exact"]["T2_1_anchor_alpha0"], temp_ctrl=r["exact"]["T2_1_temp_ctrl"],
            boosted=r["exact"][ARM], standalone=r["exact"]["standalone"], negctrl=r["exact"]["negctrl_standalone"]["mean"],
            delta=d["delta"], z=d["z"], d_m1=d["d_m1"], d_m2=d["d_m2"],
            delta_vs_temp_ctrl=r["delta"]["boosted_vs_temp_ctrl"]["delta"], z_vs_temp_ctrl=r["delta"]["boosted_vs_temp_ctrl"]["z"],
            lock=dict(gamma=r["inner_lock"]["gamma_star"], gamma2=r["inner_lock"].get("gamma2_star", 0.0), tau=r["inner_lock"]["tau_star"], tau_ctrl=r["inner_lock"]["tau_ctrl"],
                      epoch={m: r["mice"][m]["epoch_star"] for m in MICE}, boundary=r["inner_lock"]["boundary_saturation"],
                      epoch_boundary={m: r["mice"][m]["epoch_boundary"] for m in MICE}),
            row_perm_err=r["gates"]["row_perm_err"], fold_verdict=r["verdict"])
    # pooled glyph-grouped paired bootstrap z (group = global glyph id across folds × mice)
    g = np.concatenate(gl)
    a, b = np.concatenate(a_rows), np.concatenate(b_rows)
    uq, inv = np.unique(g, return_inverse=True)
    cnt = np.bincount(inv)
    ga, gb = np.bincount(inv, a) / cnt, np.bincount(inv, b) / cnt
    z_pool = float(paired_sample_bootstrap_z(gb, ga, seed=121)["z"])
    new_4f = float(np.mean([v["boosted"]["mean"] for v in folds.values()]))
    old_4f = float(np.mean([v["T2_1"]["mean"] for v in folds.values()]))
    tc_4f = float(np.mean([v["temp_ctrl"]["mean"] for v in folds.values()]))
    assert abs(old_4f - pre["mean_4f"]) < 1e-6, "4-fold α=0 anchor does not reproduce the shipped 33.330"
    d4 = new_4f - old_4f
    dm1 = float(np.mean([v["d_m1"] for v in folds.values()]))
    dm2 = float(np.mean([v["d_m2"] for v in folds.values()]))
    n_pos = int(sum(v["delta"] > 0 for v in folds.values()))
    gate = dict(
        folds_run=4, folds_positive=n_pos, folds_positive_pass=bool(n_pos >= 3),
        negctrl_max=float(max(v["negctrl"] for v in folds.values())), negctrl_pass=bool(max(v["negctrl"] for v in folds.values()) <= 14.5),
        shipped_CV=old_4f, new_verified_CV=new_4f, temp_ctrl_CV=tc_4f, delta_CV=d4, delta_vs_temp_ctrl_CV=new_4f - tc_4f,
        z_grouped_pooled=z_pool, z_pass=bool(z_pool >= 3.0), mean_d_m1=dm1, mean_d_m2=dm2, mouse_floor_pass=bool(min(dm1, dm2) >= -0.15),
        LB_contrib=d4 / 3, lb_threshold_pass=bool(d4 / 3 >= 0.50))
    allowed = bool(gate["folds_positive_pass"] and gate["negctrl_pass"] and gate["z_pass"] and gate["mouse_floor_pass"] and gate["lb_threshold_pass"])
    lock = dict(epoch={m: int(snap([v["lock"]["epoch"][m] for v in folds.values()], EPOCH_GRID, True)) for m in MICE},
                gamma=float(snap([v["lock"]["gamma"] for v in folds.values()], GAMMAS)),
                gamma2=float(snap([v["lock"]["gamma2"] for v in folds.values()], G2)),
                tau=float(snap([v["lock"]["tau"] for v in folds.values()], TAUS)),
                rule="median of the 4 per-fold inner-LODO locks, snapped to the grid (ties → smaller)")
    out = dict(experiment="EXP122B_T2_LDA_FUSION_STAGE3" if VARIANT == "B" else "EXP122_T2_CROSSDAY_BOOSTED_STAGE3", variant=VARIANT, arm=ARM, folds=folds, gate=gate, refit_lock=lock, package_allowed=allowed,
               verdict="MULTIFOLD_PASS_PACKAGE" if allowed else ("MULTIFOLD_VERIFIED_BELOW_PACKAGE_BAR" if (d4 > 0 and gate["z_pass"]) else "MULTIFOLD_FAIL"))
    (RUNS / f"exp122_t2_crossday/STAGE3_T2{VARIANT}.json").write_text(json.dumps(clean(out), indent=1))
    print(json.dumps(clean(out), indent=1))


if __name__ == "__main__":
    main()
