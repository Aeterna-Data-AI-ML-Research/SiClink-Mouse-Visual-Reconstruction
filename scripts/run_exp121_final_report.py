#!/usr/bin/env python3
"""EXP121_GM_FINAL — merge Phase 0 parts, atomic-run reports, Stage-3 gate and package verification into
runs/exp121_master/{PHASE0_AUDIT.json, FINAL_EXECUTIVE_REPORT.md, FINAL_EXECUTIVE_REPORT.json}. Read-only on results;
crashes loudly if a required report is missing."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/Volumes/pics/kaggle/SiClink/Untitled")
os.chdir("/Volumes/pics/kaggle/SiClink/Untitled")

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
ROOT = Path.cwd()
RUNS = ROOT / "runs"
OUT = RUNS / "exp121_master"
LB, TOP1 = 47.66162, 59.05967
J = lambda p: json.loads(Path(p).read_text())
f2 = lambda x: "—" if x is None else f"{x:.3f}"
sg = lambda x: "—" if x is None else f"{x:+.3f}"


def best(d, key="fast_delta"):
    k = max(d, key=lambda a: d[a][key])
    return k, d[k][key]


def main():
    t3, t2, t1 = J(OUT / "phase0_t3.json"), {f: J(OUT / f"phase0_t2_f{f}.json") for f in (0, 1)}, J(OUT / "phase0_t1.json")
    r1, r2, r3 = J(RUNS / "exp121_t3_boosted/REPORT.json"), J(RUNS / "exp122_t2_crossday/REPORT_f0.json"), J(RUNS / "exp123_fullbank_twin/REPORT.json")
    sA = J(RUNS / "exp122_t2_crossday/STAGE3_T2.json")  # pre-specified EXP122 multi-fold gate (must exist)
    sBp = RUNS / "exp122_t2_crossday/STAGE3_T2B.json"
    sB = J(sBp) if sBp.exists() else None  # post-hoc EXP122B extension
    rB = J(RUNS / "exp122_t2_crossday/REPORT_B_f0.json") if sB is not None else None
    ok = lambda s_: bool(s_ is not None and s_["gate"]["folds_positive_pass"] and s_["gate"]["z_pass"] and s_["gate"]["negctrl_pass"] and s_["gate"]["mouse_floor_pass"])
    pkp = OUT / "PACKAGE_VERIFY.json"
    pk = J(pkp) if pkp.exists() else None
    if pk is not None:
        s3 = sB if pk["variant"] == "B" else sA
        assert s3["package_allowed"] is True and pk["refit_lock"] == s3["refit_lock"]
    else:  # scoreboard uses the best multi-fold-VERIFIED variant (packaging is a separate, stricter bar)
        cands = [s_ for s_ in (sA, sB) if ok(s_)]
        s3 = max(cands, key=lambda s_: s_["gate"]["delta_CV"]) if cands else sA
    s3_name = "EXP122B" if s3 is sB else "EXP122"
    ps = subprocess.run("ps -eo pid,command | grep -i exp120 | grep -v grep", shell=True, stdout=subprocess.PIPE, text=True).stdout.strip()
    lingering = [l for l in ps.splitlines() if l.strip()]

    # ───────────── Phase 0 ─────────────
    P0 = []

    def row(test, scope, kind, arm, delta, exact, verdict, note=""):
        P0.append(dict(test=test, scope=scope, metric=kind, best_arm=arm, best_delta=delta, exact_PNG=exact, verdict=verdict, note=note))

    sa = {k: v for k, v in t3["test1"].items() if k.endswith("standalone")}
    st = {k: v for k, v in t3["test1"].items() if k.endswith("stack")}
    row("1 task1-noise Σ⁻¹ pool", "T3 f0 R=1 standalone", "fast utility", *best(sa), "not run (< +0.40)", "FAIL")
    row("1 task1-noise Σ⁻¹ pool", "T3 f0 R=1 through exp70 stack", "fast utility", *best(st), "not run (< +0.40)", "FAIL")
    for f, d in t2.items():
        a = {k: v for k, v in d["test1"].items() if k.endswith("vs_T2_1") and not k.startswith("hooked")}
        row("1 task1-noise Σ⁻¹ pool", f"T2 f{f} ({d['heldout'].replace('session', 's')})", "fast utility", *best(a), "not run (< +0.40)", "FAIL")
    k3 = {k: v for k, v in t3["test2"].items() if k.startswith("t_nu")}
    ku = lambda v: v if isinstance(v, list) else [v]
    kr = lambda d_: "/".join(f"{min(x['excess_kurtosis'] for x in ku(d_[f'kurtosis_{m}'])):.1f}–{max(x['excess_kurtosis'] for x in ku(d_[f'kurtosis_{m}'])):.1f}" for m in ("mice1", "mice2"))
    row("2 Student-t Mahalanobis", "T3 f0 R=1", "fast utility", *best(k3), "not run (< +0.40)", "FAIL", f"excess kurtosis m1/m2 {kr(t3['test2'])}")
    for f, d in t2.items():
        a = {k: v for k, v in d["test2"].items() if k.startswith("t_nu")}
        row("2 Student-t Mahalanobis", f"T2 f{f} ({d['heldout'].replace('session', 's')})", "fast utility", *best(a), "not run (< +0.40)", "FAIL",
            f"excess kurtosis m1/m2 {kr(d['test2'])}")
    for f, d in t2.items():
        k, v = best(d["test3"])
        row("3 T2 Σ_day_drift + transfer", f"T2 f{f} ({d['heldout'].replace('session', 's')})", "fast utility", k, v, "not run (< +0.40)", "FAIL",
            f"d_m1 {d['test3'][k]['fast_d_m1']:+.3f} / d_m2 {d['test3'][k]['fast_d_m2']:+.3f}")
    for f, v in t1["cv"].items():
        x = v["mice2"]
        row("4 T1 refine asymmetry (mice2 NO_REFINE)", f"T1 {f} R=4", "REAL exact OCF", "mice2 NO_REFINE vs shipped", x["delta_NO_REFINE_minus_shipped_R4"],
            f"{x['NO_REFINE']['R4']:.3f} vs {x['shipped_cached_WITH_REFINE']['R4']:.3f}", "FAIL", f"B_R16 Δ {x['delta_B_R16']:+.3f}, z_glyph {x['z_glyph']:+.2f}")
    for m, x in t1["public"].items():
        row("4 T1 refine asymmetry", f"T1 public 10v10 {m}", "exact pairwise OCF", "NO_REFINE − WITH_REFINE", x["delta_pair_ocf_NO_minus_WITH"],
            f"{x['NO_REFINE']['pair_exact_ocf']:.2f} vs {x['WITH_REFINE']['pair_exact_ocf']:.2f}", "FAIL",
            f"agree {x['NO_REFINE']['agree10_pct']:.1f}% vs {x['WITH_REFINE']['agree10_pct']:.1f}%")
    passed = [r for r in P0 if r["verdict"] == "PASS"]
    audit = dict(
        exp120_lingering_processes=lingering,
        parity=dict(exp70_fold0_archived=t3["parity"]["fold0_archived_mean"], exp70_fold0_regen=t3["parity"]["fold0_regen_mean"],
                    exp70_note=t3["parity"]["note"], T2_1_fold0=t2[0]["parity"]["mean"], T2_1_fold1=t2[1]["parity"]["mean"],
                    T2_1_fold0_per_mouse={m: t2[0]["parity"][m]["regen_exact"] for m in ("mice1", "mice2")},
                    asserted=dict(exp70=22.520, T2_1=38.982)),
        pass_threshold_fast=0.40, table=P0, items_passed=[r["test"] for r in passed],
        consequence="No Phase-0 item cleared +0.40 → none fed into Runs 1–3 (Run 2 used NO transfer-denoised queries).",
        parts=dict(t3=t3, t2_f0=t2[0], t2_f1=t2[1], t1=t1))
    (OUT / "PHASE0_AUDIT.json").write_text(json.dumps(audit, indent=1))

    # ───────────── Master atomic ledger ─────────────
    e1, d1 = r1["exact"], r1["delta"]
    e2, d2 = r2["exact"], r2["delta"]
    e3, e3b, d3 = r3["exact_T3"], r3["exact_T2"], r3["delta"]
    tri = lambda e: f"{e['m1']:.2f}/{e['m2']:.2f}/{e['mean']:.2f}"
    L = [
        dict(exp_id="EXP121_T3_BOOSTED_METRIC", task="T3", hypothesis="full-bank 2,408-way residual-boosted metric encoder (10·U) lifts exp70",
             pure_standalone_PNG=tri(e1["standalone"]), temp_ctrl_PNG=e1["exp70_temp_ctrl"]["mean"], boosted_or_fused_PNG=e1["exp70_fused"]["mean"],
             delta_vs_shipped=d1["fused_vs_archived_shipped"]["delta"], folds_verified="1/2 (f0)", z_grouped=d1["fused_vs_archived_shipped"]["z"],
             row_perm_err=r1["gates"]["row_perm_err"], negctrl_PNG=r1["gates"]["negctrl_exact_PNG"], verdict=r1["verdict"],
             note=f"vs regen α=0 anchor {e1['exp70_anchor_alpha0']['mean']:.3f}: Δ {d1['fused_vs_regen_anchor']['delta']:+.3f} (z {d1['fused_vs_regen_anchor']['z']:+.2f}); "
                  f"on own exp50 base {e1['base_anchor']['mean']:.3f}→{e1['base_boosted']['mean']:.3f} (Δ {d1['boosted_vs_base_anchor']['delta']:+.3f}, z {d1['boosted_vs_base_anchor']['z']:.2f}) — "
                  "the exp69/70 reranker already captures this signal"),
        dict(exp_id="EXP122_T2_CROSSDAY_BOOSTED", task="T2", hypothesis="cross-day invariant residual-boosted metric encoder (unit dropout .30, gain jitter, dead_p0.25) lifts T2_1",
             pure_standalone_PNG=tri(e2["standalone"]), temp_ctrl_PNG=e2["T2_1_temp_ctrl"]["mean"], boosted_or_fused_PNG=e2["T2_1_boosted"]["mean"],
             delta_vs_shipped=d2["boosted_vs_T2_1"]["delta"], folds_verified=f"4/4 ({sA['gate']['folds_positive']}/4 positive)",
             z_grouped=d2["boosted_vs_T2_1"]["z"], row_perm_err=r2["gates"]["row_perm_err"], negctrl_PNG=r2["gates"]["negctrl_exact_PNG"],
             verdict=f"f0 {r2['verdict']} → {sA['verdict']}",
             note=f"f0 vs temp_ctrl Δ {d2['boosted_vs_temp_ctrl']['delta']:+.3f} (z {d2['boosted_vs_temp_ctrl']['z']:.2f}); d_m1 {d2['boosted_vs_T2_1']['d_m1']:+.3f} / d_m2 {d2['boosted_vs_T2_1']['d_m2']:+.3f}"
                  + f"; 4-fold {sA['gate']['shipped_CV']:.3f}→{sA['gate']['new_verified_CV']:.3f} (Δ {sA['gate']['delta_CV']:+.3f}, pooled z {sA['gate']['z_grouped_pooled']:.2f})"),
        dict(exp_id="EXP123_FULLBANK_CONTRASTIVE_TWIN", task="T3", hypothesis="full-bank GenCE_R1 SharedV1Core twin templates (zero KRR) beat EXP112 19.96 / Base_KRR_Dual 20.30 or lift exp70",
             pure_standalone_PNG=tri(e3["twin_standalone_zeroKRR"]), temp_ctrl_PNG=e3["exp70_temp_ctrl"]["mean"], boosted_or_fused_PNG=e3["exp70_fused_twin"]["mean"],
             delta_vs_shipped=d3["T3_fused_vs_archived"]["delta"], folds_verified="1/2 (f0)", z_grouped=d3["T3_fused_vs_archived"]["z"],
             row_perm_err=r3["row_perm_err"], negctrl_PNG=r3["gates"]["negctrl_T3"], verdict=r3["verdict"],
             note=f"KRR-LDA(10·U) standalone {e3['base_krr_lda_standalone']['mean']:.3f}, dual twin+KRR {e3['dual_twin_krr_standalone']['mean']:.3f}; "
                  f"vs regen anchor Δ {d3['T3_fused_vs_regen_anchor']['delta']:+.3f} (z {d3['T3_fused_vs_regen_anchor']['z']:+.2f})"),
        dict(exp_id="EXP123_FULLBANK_CONTRASTIVE_TWIN", task="T2", hypothesis="same twin, Σ_day_drift LDA on s4: beat EXP112 33.33 / Base_KRR_Dual 35.48 or lift T2_1",
             pure_standalone_PNG=tri(e3b["twin_standalone_zeroKRR"]), temp_ctrl_PNG=e3b["T2_1_temp_ctrl"]["mean"], boosted_or_fused_PNG=e3b["T2_1_fused_twin"]["mean"],
             delta_vs_shipped=d3["T2_fused_vs_T2_1"]["delta"], folds_verified="1/4 (f0 s4)", z_grouped=d3["T2_fused_vs_T2_1"]["z"],
             row_perm_err=r3["row_perm_err"], negctrl_PNG=r3["gates"]["negctrl_T2"], verdict=r3["verdict"],
             note=f"KRR-LDA(10·U) standalone {e3b['base_krr_lda_standalone']['mean']:.3f}, dual twin+KRR {e3b['dual_twin_krr_standalone']['mean']:.3f}"),
    ]

    if rB is not None:
        eB, dB = rB["exact"], rB["delta"]
        L.insert(2, dict(
            exp_id="EXP122B_T2_LDA_FUSION (post-hoc ext.)", task="T2",
            hypothesis="add the closed-form 10·U Σ_day_drift KRR-LDA evidence as a 2nd inner-locked term on top of EXP122 (zero new training)",
            pure_standalone_PNG=tri(eB["standalone"]), temp_ctrl_PNG=eB["T2_1_temp_ctrl"]["mean"], boosted_or_fused_PNG=eB["T2_1_boosted_lda"]["mean"],
            delta_vs_shipped=dB["boosted_vs_T2_1"]["delta"], folds_verified=f"4/4 ({sB['gate']['folds_positive']}/4 positive)",
            z_grouped=dB["boosted_vs_T2_1"]["z"], row_perm_err=rB["gates"]["row_perm_err"], negctrl_PNG=rB["gates"]["negctrl_exact_PNG"],
            verdict=f"f0 {rB['verdict']} → {sB['verdict']}",
            note=f"f0: LDA-only fusion {eB['T2_1_lda_only']['mean']:.3f}, vs EXP122 arm Δ {dB['boosted_lda_vs_exp122']['delta']:+.3f} (z {dB['boosted_lda_vs_exp122']['z']:.2f}), "
                 f"vs temp_ctrl Δ {dB['boosted_vs_temp_ctrl']['delta']:+.3f}; 4-fold {sB['gate']['shipped_CV']:.3f}→{sB['gate']['new_verified_CV']:.3f} "
                 f"(Δ {sB['gate']['delta_CV']:+.3f}, pooled z {sB['gate']['z_grouped_pooled']:.2f}); standalone column = pure LDA; γ2 boundary-saturated in "
                 f"{sum(v['lock']['boundary'].get('gamma2', False) for v in sB['folds'].values())}/4 folds"))

    # ───────────── 6-slot scoreboard (task × mouse) ─────────────
    pre = J(RUNS / "exp96_session_native/REPORT_exp96.json")["preflight"]["T2_1"]
    t2_ship = {m: sum(pre["per_day"][k][m]["t21"] for k in pre["per_day"]) / 4 for m in ("mice1", "mice2")}
    verified = ok(s3)
    slots = []
    for m in ("mice1", "mice2"):
        slots.append(dict(slot=f"T1 {m}", shipped_CV="f4/f5 R=4 62.26/61.20 (task mean)" if m == "mice1" else
                          f"{(t1['cv']['f4']['mice2']['shipped_cached_WITH_REFINE']['R4'] + t1['cv']['f5']['mice2']['shipped_cached_WITH_REFINE']['R4']) / 2:.3f} (f4/f5 R=4)",
                          new_verified_CV=None, delta_CV=0.0, LB_contrib=0.0, note="no candidate (Phase-0 test 4 FAIL)"))
    for i, m in enumerate(("mice1", "mice2")):
        new = sum(v["boosted"][f"m{i + 1}"] for v in s3["folds"].values()) / 4
        d = new - t2_ship[m]
        slots.append(dict(slot=f"T2 {m}", shipped_CV=f"{t2_ship[m]:.3f} (4-fold)", new_verified_CV=new if verified else None,
                          delta_CV=d if verified else 0.0, LB_contrib=d / 6 if verified else 0.0,
                          note=f"{s3_name} 4-fold exact PNG" if verified else f"{s3_name} 4-fold Δ {d:+.3f} NOT verified (gate failed)"))
    for m, a in (("mice1", 24.380), ("mice2", 20.659)):
        slots.append(dict(slot=f"T3 {m}", shipped_CV=f"{a:.3f} (f0; task 2-fold 22.58)", new_verified_CV=None, delta_CV=0.0, LB_contrib=0.0,
                          note="EXP121/EXP123 KILL"))
    d_t2 = s3["gate"]["delta_CV"] if verified else 0.0
    d_lb = d_t2 / 3
    tag = "TRUE_LEAP (>= +2.28)" if d_lb >= 2.28 else ("BANKABLE_STEP (+0.50..+2.27)" if d_lb >= 0.50 else "NO_GAIN (< +0.50)")
    est = LB + d_lb
    if pk is not None:
        status = dict(status="PACKAGE_BUILT_NOT_UPLOADED", path=pk["path"], sha256=pk["sha256"], verifier=f"{pk['verifier']['pass_count']}/14",
                      gate15_mean_OCF=pk["gate15"]["mean"], gate15=pk["gate15"]["per_mouse"], gate16=pk["gate16"]["per_mouse"],
                      diff_vs_safe_floor=pk["diff_vs_safe_floor"], all_black=pk["all_black"], all_white=pk["all_white"], banned_grep_hits=pk["banned_grep"]["hits"],
                      refit_lock=pk["refit_lock"])
    else:
        status = dict(status="NO_PACKAGE_BUILT", safe_floor="submissions/exp100_safe_floor/kaggle_submission.zip",
                      safe_floor_sha256="47bb9e10b94862c266969282b972cf879f3231372a9940d89b2f04b9f7724f73")
    status["ALLOW_KAGGLE_SUBMIT"] = False
    status["uploaded"] = False
    disclosures = [
        "exp70 parity: archived Fold-0 = 22.520 asserted from runs/exp70_union_reranker; the regenerated stack uses exp96-retrained net/ranker (22.608). Run 1/3 deltas are reported vs BOTH.",
        "Run 1 design: one structural diagnosis (raw-mean vs KRR prototypes) and one 12-epoch test looked at mice2 outer rep-3 queries before the final design was fixed; all HP/epoch/γ/T selection afterwards used the inner split only. Run 1 is a KILL, so this cannot inflate a shipped number.",
        "Run 1 inner γ/T were tuned on an exp50-style inner base and applied to exp70 `revised` on the outer fold.",
        "Loss deviates from a pure residual loss: learnable base calibration κ and a 0.5·standalone-CE term were added (needed to stop the residual from collapsing).",
        "Runs 1/2 train one net per mouse (no shared backbone → joint interleaving n/a); zero BatchNorm everywhere.",
        "Run 2 inner LODO: features/GEVP are fit on s1..s3 (incl. the inner val day), inner L_base has no matcher; the held-out outer day is never used. Target-day statistics are label-free (own-day centring/scale, split-half dead weights) exactly as in shipped T2_1.",
        "Run 3 (B) is a logit-level template replacement/fusion in 10·U LDA space, not an internal swap inside exp74 view+score_time; the same twin (reps {0,1,2}) is reused for T2; its row_perm_err is relative.",
        "Phase-0 test 4 evaluated the asymmetric arm on mice2 only (mice1 keeps WITH_REFINE = shipped); the regenerated WITH_REFINE stack differs slightly from the cached shipped logits (corr 0.99998).",
        "EXP112 (19.96/33.33) and Base_KRR_Dual (20.30/35.48) reference numbers are the user-supplied constants, not re-measured.",
        "Refit hyper-parameters = median of the 4 per-fold inner locks; the refit itself (4 source days → session 5) has no labelled validation by construction.",
        "EXP122B is a POST-HOC extension, not one of the three pre-specified atomic runs: it was designed after seeing the EXP122 (4 folds) and EXP123 (fold 0) outer results. "
        "It adds zero training, its (γ1, γ2, τ) are locked on inner LODO folds only and γ2 = 0 reproduces EXP122 bit-exactly, but the decision to add the term was informed by outer-fold evidence.",
        "The estimated LB is shipped LB + ΔCV/3; CV→LB transfer for Task 2 is not guaranteed (shipped T2 CV 33.33 is itself a 4-fold mean with 25.5–46.4 per-cell spread).",
    ]
    rep = dict(experiment="EXP121_GM_FINAL", shipped_LB=LB, rank1_LB=TOP1, phase0=P0, ledger=L, scoreboard=slots,
               total_delta_LB=d_lb, tag=tag, estimated_LB_if_submitted=est, gap_to_rank1_after=TOP1 - est, submission=status,
               scoreboard_variant=s3_name,
               stage3_T2={n: dict(gate=s_["gate"], folds={k: dict(T2_1=v["T2_1"]["mean"], boosted=v["boosted"]["mean"], delta=v["delta"], z=v["z"],
                                                                 d_m1=v["d_m1"], d_m2=v["d_m2"], lock=v["lock"], negctrl=v["negctrl"]) for k, v in s_["folds"].items()},
                                  refit_lock=s_["refit_lock"], verdict=s_["verdict"], package_allowed=s_["package_allowed"])
                          for n, s_ in (("EXP122", sA), ("EXP122B", sB)) if s_ is not None},
               disclosures=disclosures)
    (OUT / "FINAL_EXECUTIVE_REPORT.json").write_text(json.dumps(rep, indent=1))

    md = ["# EXP121_GM_FINAL — Executive Report", "", f"Shipped LB **{LB}** (#24) · #1 = {TOP1} · `ALLOW_KAGGLE_SUBMIT = False` · nothing uploaded.", "",
          "## 1. Phase 0 (closed-form, zero training)", "",
          f"Parity: exp70 f0 archived **{t3['parity']['fold0_archived_mean']:.3f}** (regen {t3['parity']['fold0_regen_mean']:.3f}); "
          f"T2_1 f0 **{t2[0]['parity']['mean']:.3f}**, f1 {t2[1]['parity']['mean']:.3f}; lingering exp120 processes: {len(lingering)}.", "",
          "| test | scope | metric | best arm | best Δ | exact | verdict | note |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['test']} | {r['scope']} | {r['metric']} | {r['best_arm']} | {r['best_delta']:+.3f} | {r['exact_PNG']} | {r['verdict']} | {r['note']} |" for r in P0]
    md += ["", "## 2. Master Atomic Ledger (Fold-0 REAL exact PNG)", "",
           "| exp_id | task | hypothesis | pure_standalone_PNG (m1/m2/mean) | temp_ctrl_PNG | boosted_or_fused_PNG | Δ_vs_shipped | folds_verified | z_grouped | row_perm_err | negctrl_PNG | verdict |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['exp_id']} | {r['task']} | {r['hypothesis']} | {r['pure_standalone_PNG']} | {r['temp_ctrl_PNG']:.3f} | {r['boosted_or_fused_PNG']:.3f} | {r['delta_vs_shipped']:+.3f} | "
           f"{r['folds_verified']} | {r['z_grouped']:.2f} | {r['row_perm_err']:.1e} | {r['negctrl_PNG']:.2f} | {r['verdict']} |" for r in L]
    md += [""] + [f"- **{r['exp_id']} ({r['task']})**: {r['note']}" for r in L]
    for nm, s_ in (("EXP122", sA), ("EXP122B (post-hoc extension)", sB)):
        if s_ is None:
            continue
        md += ["", f"### {nm} Stage-3 multi-fold (Task 2, leave-one-day-out, REAL exact PNG)", "",
               "| fold | T2_1 (α=0) | temp_ctrl | boosted | Δ | z | d_m1 | d_m2 | negctrl | γ1*/γ2*/τ* | E* m1/m2 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {k} | {v['T2_1']['mean']:.3f} | {v['temp_ctrl']['mean']:.3f} | {v['boosted']['mean']:.3f} | {v['delta']:+.3f} | {v['z']:.2f} | {v['d_m1']:+.3f} | {v['d_m2']:+.3f} | "
               f"{v['negctrl']:.2f} | {v['lock']['gamma']}/{v['lock'].get('gamma2', 0.0)}/{v['lock']['tau']} | {v['lock']['epoch']['mice1']}/{v['lock']['epoch']['mice2']} |" for k, v in s_["folds"].items()]
        g = s_["gate"]
        md += [f"| **4-fold** | **{g['shipped_CV']:.3f}** | {g['temp_ctrl_CV']:.3f} | **{g['new_verified_CV']:.3f}** | **{g['delta_CV']:+.3f}** | **{g['z_grouped_pooled']:.2f}** (pooled) | "
               f"{g['mean_d_m1']:+.3f} | {g['mean_d_m2']:+.3f} | max {g['negctrl_max']:.2f} | | |", "",
               f"Gate: {g['folds_positive']}/4 folds positive, pooled z {g['z_grouped_pooled']:.2f}, LB contribution {g['LB_contrib']:+.3f} "
               f"(package bar +0.50 → {'PASS' if g['lb_threshold_pass'] else 'FAIL'}) → **{s_['verdict']}**."]
    md += ["", "## 3. 6-slot verified multi-fold scoreboard vs 47.66162", "", "| slot | shipped_CV | new_verified_CV | Δ_CV | LB_contrib |", "|---|---|---|---|---|"]
    md += [f"| {s['slot']} | {s['shipped_CV']} | {f2(s['new_verified_CV'])} | {s['delta_CV']:+.3f} | {s['LB_contrib']:+.3f} |" for s in slots]
    md += ["", f"Slot LB_contrib = Δ_slot/6 (task Δ/3, two mice per task). **Total ΔLB = {d_lb:+.3f} → {tag}**.",
           (f"**Estimated LB if the candidate is submitted: {LB} {d_lb:+.3f} ≈ {est:.2f}**" if pk is not None else
            f"**Estimated LB of the best verified-but-unpackaged candidate ({s3_name}): {LB} {d_lb:+.3f} ≈ {est:.2f}**") + f" (gap to #1 after: {TOP1 - est:.2f}).", "",
           "## 4. Submission status", ""]
    if pk is not None:
        md += [f"- `{pk['path']}` — SHA256 `{pk['sha256']}` — **NOT uploaded, awaiting approval**",
               f"- Verifier {pk['verifier']['pass_count']}/14; Task 1 / Task 3 rows byte-identical to safe floor; Task 2 changed rows: {pk['diff_vs_safe_floor']['task2']['changed']}/5496",
               f"- Gate-15 anchor proximity (exact OCF new vs shipped, Task 2): {pk['gate15']['mean']:.2f} ≥ 65.0",
               f"- Gate-16: {pk['gate16']['per_mouse']}; all-black {pk['all_black']}, all-white {pk['all_white']}; banned-identifier grep hits: {pk['banned_grep']['hits']}",
               f"- Refit lock: {pk['refit_lock']}"]
    else:
        md += ["- `NO_PACKAGE_BUILT` — safe floor `submissions/exp100_safe_floor/kaggle_submission.zip` remains the live submission."]
    md += ["", "## Disclosures", ""] + [f"- {d}" for d in disclosures]
    (OUT / "FINAL_EXECUTIVE_REPORT.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
