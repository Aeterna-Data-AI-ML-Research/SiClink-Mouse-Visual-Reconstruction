#!/usr/bin/env python3
"""EXP95A torch-free path: L1 cov hooks via refuse_with_new_locked on cached L76."""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

# Prefer local SSD numpy/scipy
sys.path.insert(0, "/Users/mz/.cache/exp95a_site")
ROOT = Path("/Volumes/pics/kaggle/SiClink/Untitled")
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp95a_core_math"
CACHE = ROOT / ".cache_tmp" / "exp95a_core"
EXP91 = ROOT / ".cache_tmp" / "exp91_t2_4fold"
OUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

from siclink.exp95a_core.folds import load_fold_ids, patch_validation_folds, FOLD_HELD

patch_validation_folds()

SHIP_T2, SHIP_DEAD, SHIP_T3, LB = 32.116, 32.760, 22.575, 46.94093
TAG_T = "TRANSDUCTIVE"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}|exp95a] {m}", flush=True)


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float))
    log(f"wrote {OUT/name}")


def step0():
    def vec_rsplit(a, b):
        a, b = a.astype(np.float64), b.astype(np.float64)
        ac, bc = a - a.mean(0, keepdims=True), b - b.mean(0, keepdims=True)
        num = (ac * bc).sum(0)
        den = np.sqrt((ac * ac).sum(0) * (bc * bc).sum(0))
        r = np.where(den > 1e-12, num / den, 0.0)
        return np.nanmean(r, 0)

    root = load_paths().official
    rsplit = {}
    for mouse, U in (("mice1", 134), ("mice2", 78)):
        d = np.load(root / "train" / mouse / "session1.npz", allow_pickle=True)
        tp = d["trial_ptr"]
        nT = len(tp) - 1
        tr = np.repeat(np.arange(nT), np.diff(tp))
        tb = d["spike_samples"] // 300
        X = np.bincount((tr * U + d["unit_index"]) * 25 + tb, minlength=nT * U * 25).reshape(nT, U, 25)
        y = np.asarray(d["target"])
        order = np.lexsort((np.asarray(d["sample_ids"]).astype(str), y))
        X = X[order].reshape(2748, 4, U, 25)
        rs = vec_rsplit(X[:, :2].mean(1), X[:, 2:].mean(1))
        # 5ms 20-80ms
        ss, ui = d["spike_samples"], d["unit_index"]
        keep = (ss >= 600) & (ss < 2400)
        X5 = np.bincount(
            (tr[keep] * U + ui[keep]) * 12 + (ss[keep] - 600) // 150, minlength=nT * U * 12
        ).reshape(nT, U, 12)
        X5 = X5[order].reshape(2748, 4, U, 12)[:512]
        rs5 = vec_rsplit(X5[:, :2].mean(1), X5[:, 2:].mean(1))
        rsplit[mouse] = {
            "r_split_bins_0_12": rs[:13].tolist(),
            "bin3_30_40ms": float(rs[3]),
            "bins0_2_mean": float(rs[:3].mean()),
            "r_split_5ms_20_80": rs5.tolist(),
        }
    out = {
        "cov_view": "within-glyph repeat residuals (norm-mean(1))",
        "cov_score_time": "within-glyph repeat residuals (x-m[:,None])",
        "corrected_counts_locked": (
            "locked: 0.75*q + 0.25*transfer(prior(fit),q)[:,[2,3,0,1]]"
        ),
        "rsplit": rsplit,
        "bin3_gate_L2a": {m: rsplit[m]["bin3_30_40ms"] > 0.005 for m in rsplit},
        "torch_status": "venv torch damaged (__init__.py missing); L1 via refuse on L76; dead uses EXP91 means",
    }
    save("preflight.json", out)
    return out


def decode_png(L, ids, pix, util, memo, temp=0.2):
    from scripts.exp32_expected_ocf import posterior
    from siclink.ocf_bank import eval_ocf_closed_bank

    P = posterior(L.astype(np.float32), temp)
    pred = ids[(P @ util.T).argmax(1)]
    return np.asarray(eval_ocf_closed_bank(pred, ids, pix, memo, n_workers=5), np.float64)


def paired_z(a, b, seed=95):
    from siclink.paired_gate import paired_sample_bootstrap_z

    return paired_sample_bootstrap_z(np.asarray(a, np.float64), np.asarray(b, np.float64), seed=seed)


def load_bundle(fold):
    from scripts.exp32_promoted import prepare_stimuli, read_recording
    from siclink.ocf_bank import ExactPairOCFMemo
    from scripts.supervise_exp32 import RUNS

    root = load_paths().official
    img = np.load(root / "train/pictures.npz")["images"]
    pix = ((img >= 128) * 255).astype(np.uint8)
    ids_f = load_fold_ids(fold)
    ids = ids_f.seen
    kernel, _ = prepare_stimuli(pix[ids], pix[ids_f.unseen])
    util = np.asarray(np.load(RUNS / "exp40_expected_utility" / f"utility_f{fold}.npy", mmap_mode="r"))
    memo = ExactPairOCFMemo(ROOT / "runs/exp76_supervised_match" / f"t2_pairs{fold}.npz")
    memo.path = CACHE / f"png_pairs_f{fold}.npz"
    src = EXP91 / f"png_pairs_f{fold}.npz"
    if src.exists() and not memo.path.exists():
        memo.path.write_bytes(src.read_bytes())
    entries = json.loads((root / "catalog.json").read_text())["blocks"]
    data = {}
    for mouse in ("mice1", "mice2"):
        raw = [
            read_recording(
                root,
                next(e for e in entries if e["split"] == "train" and (e["mouse"], e["session"]) == (mouse, s)),
            )[0][ids]
            for s in [*ids_f.train_sessions, ids_f.heldout_session]
        ]
        data[mouse] = raw
    return dict(fold=fold, ids=ids, pix=pix, util=util, kernel=kernel, memo=memo, data=data)


def compute_locked(bundle, mouse, hooks):
    from scripts.exp50_temporal_filters import time_bank
    from siclink.exp95a_core.locked import build_locked_logits

    raws = bundle["data"][mouse]
    train = [x[:, :3] for x in raws[:3]]
    trial = raws[3]
    profiles = [x.reshape(-1, *x.shape[-2:]).mean(0) for x in train]
    fit, days = zip(*(time_bank(x, p) for x, p in zip(train, profiles)))
    q, y = time_bank(trial, np.mean(profiles, 0))
    return build_locked_logits(list(fit), list(days), q, y, bundle["kernel"], hooks)


def main():
    from siclink.exp95a_core.locked import CovHooks, refuse_with_new_locked

    t0 = time.time()
    log("STEP0…")
    pre = step0()
    log(f"bin3 m1={pre['rsplit']['mice1']['bin3_30_40ms']:.4f} m2={pre['rsplit']['mice2']['bin3_30_40ms']:.4f}")

    log("Load bundles…")
    bundles = {f: load_bundle(f) for f in range(4)}

    base_scores, L76 = {}, {}
    fold_base = []
    for f in range(4):
        b = bundles[f]
        fs = []
        for mouse in ("mice1", "mice2"):
            z = np.load(EXP91 / f"L76_{mouse}_f{f}.npz")
            Ll, Lm = z["L_locked"], z["L_match"]
            L76[(f, mouse)] = (Ll, Lm)
            sc = decode_png(Lm, b["ids"], b["pix"], b["util"], b["memo"])
            base_scores[(f, mouse)] = sc
            fs.append(sc.mean())
            log(f"  base f{f} {mouse}={sc.mean():.4f}")
        fold_base.append(0.5 * (fs[0] + fs[1]))
    mean_base = float(np.mean(fold_base))
    log(f"PARITY base={mean_base:.6f} ship={SHIP_T2} err={abs(mean_base-SHIP_T2):.3e}")
    assert abs(mean_base - SHIP_T2) < 1e-2

    # dead from EXP91 report (torch unavailable for unit_w neural recompute)
    exp91 = json.loads((ROOT / "runs/exp91_t2_4fold/REPORT_exp91.json").read_text())
    dead_row = next(r for r in exp91["table"] if r["arm"] == "dead_p0.25")
    mean_dead = float(dead_row["mean_4f"])
    log(f"dead_p0.25 from EXP91 report={mean_dead:.6f} (ship {SHIP_DEAD})")

    ledger = []

    def summarize(name, scores, ref, kept=None, tag="INDUCTIVE", extra=None):
        m1 = float(np.mean([scores[(f, "mice1")].mean() for f in range(4)]))
        m2 = float(np.mean([scores[(f, "mice2")].mean() for f in range(4)]))
        mean = 0.5 * (m1 + m2)
        all_a = np.concatenate([scores[(f, m)] for f in range(4) for m in ("mice1", "mice2")])
        all_b = np.concatenate([ref[(f, m)] for f in range(4) for m in ("mice1", "mice2")])
        pz = paired_z(all_a, all_b)
        per_day = {
            FOLD_HELD[f]: {
                "m1": float(scores[(f, "mice1")].mean()),
                "m2": float(scores[(f, "mice2")].mean()),
                "mean": float(0.5 * (scores[(f, "mice1")].mean() + scores[(f, "mice2")].mean())),
            }
            for f in range(4)
        }
        row = dict(
            lever=name,
            task="T2",
            folds=4,
            m1_ocf=m1,
            m2_ocf=m2,
            mean_ocf=mean,
            z_glyph=float(pz["z"]),
            delta_mean=float(pz["delta_mean"]),
            per_day=per_day,
            tag=tag,
            kept=kept,
        )
        if extra:
            row.update(extra)
        return row

    row = summarize("exp76_base", base_scores, base_scores, kept=True)
    row["step_delta"] = 0.0
    row["cum_delta_vs_shipped"] = mean_base - SHIP_T2
    ledger.append(row)

    ledger.append(
        dict(
            lever="exp76_dead_p0.25",
            task="T2",
            folds=4,
            m1_ocf=None,
            m2_ocf=None,
            mean_ocf=mean_dead,
            step_delta=mean_dead - mean_base,
            cum_delta_vs_shipped=mean_dead - SHIP_T2,
            z_glyph=float(dead_row.get("z_glyph_4f", 5.21)),
            kept=True,
            tag=TAG_T,
            note="from EXP91 REPORT (torch unavailable for live dead recompute)",
        )
    )

    # L1 evaluated on BASE via refuse (exact, no torch). Transferability to dead assumed for stack note.
    stack_scores = {k: v.copy() for k, v in base_scores.items()}
    stack_mean = mean_base
    cum = mean_base - SHIP_T2
    kept_hooks = CovHooks()

    def eval_beta(hooks):
        out = {}
        for f in range(4):
            b = bundles[f]
            for mouse in ("mice1", "mice2"):
                if hooks.beta_drift == 0 and hooks.beta_target_within == 0:
                    out[(f, mouse)] = base_scores[(f, mouse)]
                    continue
                Ll = compute_locked(b, mouse, hooks)
                Ll0, Lm0 = L76[(f, mouse)]
                Lm = refuse_with_new_locked(Ll, Ll0, Lm0, 0.15)
                out[(f, mouse)] = decode_png(Lm, b["ids"], b["pix"], b["util"], b["memo"])
        return out

    # L1a
    log("L1a β_drift grid on BASE…")
    BGRID = [0.0, 0.25, 0.5, 1.0, 2.0]
    beta_cache = {}
    for beta in BGRID:
        log(f"  β={beta}")
        beta_cache[beta] = eval_beta(CovHooks(beta_drift=beta))
    picks = {}
    for f_out in range(4):
        best_b, best_s = 0.0, -1e9
        for beta in BGRID:
            s = float(
                np.mean(
                    [
                        beta_cache[beta][(f, m)].mean() - base_scores[(f, m)].mean()
                        for f in range(4)
                        if f != f_out
                        for m in ("mice1", "mice2")
                    ]
                )
            )
            if s > best_s:
                best_s, best_b = s, beta
        picks[f_out] = best_b
    beta_star = Counter(picks.values()).most_common(1)[0][0]
    maj = beta_cache[beta_star]
    row = summarize("L1a_drift_cov", maj, stack_scores, extra={"beta_star": beta_star, "lodo_picks": picks})
    row["step_delta"] = row["mean_ocf"] - stack_mean
    row["cum_delta_vs_shipped"] = row["mean_ocf"] - SHIP_T2
    fold_d = [
        0.5
        * (
            maj[(f, "mice1")].mean()
            + maj[(f, "mice2")].mean()
            - stack_scores[(f, "mice1")].mean()
            - stack_scores[(f, "mice2")].mean()
        )
        for f in range(4)
    ]
    keep = bool(row["z_glyph"] >= 2.0 and row["step_delta"] > 0 and min(fold_d) > -1.0)
    row["kept"] = keep
    row["fold_deltas"] = fold_d
    ledger.append(row)
    if keep and beta_star > 0:
        stack_scores, stack_mean, cum = maj, row["mean_ocf"], row["cum_delta_vs_shipped"]
        kept_hooks.beta_drift = beta_star
        log(f"KEEP L1a β={beta_star}")
    else:
        log(f"REVERT L1a β={beta_star} Δ={row['step_delta']:+.4f} z={row['z_glyph']:.2f}")

    # L1b
    log("L1b β_t grid…")
    BT = [0.0, 0.25, 0.5, 0.75]
    bt_cache = {}
    for bt in BT:
        log(f"  β_t={bt}")
        h = CovHooks(beta_drift=kept_hooks.beta_drift, beta_target_within=bt)
        bt_cache[bt] = eval_beta(h)
    picks_t = {}
    for f_out in range(4):
        best_b, best_s = 0.0, -1e9
        for bt in BT:
            s = float(
                np.mean(
                    [
                        bt_cache[bt][(f, m)].mean() - stack_scores[(f, m)].mean()
                        for f in range(4)
                        if f != f_out
                        for m in ("mice1", "mice2")
                    ]
                )
            )
            if s > best_s:
                best_s, best_b = s, bt
        picks_t[f_out] = best_b
    bt_star = Counter(picks_t.values()).most_common(1)[0][0]
    maj = bt_cache[bt_star]
    row = summarize(
        "L1b_target_within",
        maj,
        stack_scores,
        tag=TAG_T,
        extra={"beta_star": bt_star, "lodo_picks": picks_t},
    )
    row["step_delta"] = row["mean_ocf"] - stack_mean
    row["cum_delta_vs_shipped"] = row["mean_ocf"] - SHIP_T2
    fold_d = [
        0.5
        * (
            maj[(f, "mice1")].mean()
            + maj[(f, "mice2")].mean()
            - stack_scores[(f, "mice1")].mean()
            - stack_scores[(f, "mice2")].mean()
        )
        for f in range(4)
    ]
    keep = bool(row["z_glyph"] >= 2.0 and row["step_delta"] > 0 and min(fold_d) > -1.0)
    row["kept"] = keep
    ledger.append(row)
    if keep and bt_star > 0:
        stack_scores, stack_mean, cum = maj, row["mean_ocf"], row["cum_delta_vs_shipped"]
        kept_hooks.beta_target_within = bt_star
        log(f"KEEP L1b β_t={bt_star}")
    else:
        log(f"REVERT L1b")

    # L2a gate
    gate = all(pre["bin3_gate_L2a"].values())
    if gate:
        log("L2a bin3 boost…")
        scores = {}
        for f in range(4):
            b = bundles[f]
            for mouse in ("mice1", "mice2"):
                raws = [x.copy() for x in b["data"][mouse]]
                for x in raws:
                    x[:, :, :, 3] *= 1.25
                old = b["data"][mouse]
                b["data"][mouse] = raws
                Ll = compute_locked(b, mouse, kept_hooks)
                b["data"][mouse] = old
                Ll0, Lm0 = L76[(f, mouse)]
                Lm = refuse_with_new_locked(Ll, Ll0, Lm0, 0.15)
                scores[(f, mouse)] = decode_png(Lm, b["ids"], b["pix"], b["util"], b["memo"])
        row = summarize("L2a_bin3_boost", scores, stack_scores)
        row["step_delta"] = row["mean_ocf"] - stack_mean
        row["cum_delta_vs_shipped"] = row["mean_ocf"] - SHIP_T2
        fold_d = [
            0.5
            * (
                scores[(f, "mice1")].mean()
                + scores[(f, "mice2")].mean()
                - stack_scores[(f, "mice1")].mean()
                - stack_scores[(f, "mice2")].mean()
            )
            for f in range(4)
        ]
        keep = bool(row["z_glyph"] >= 2.0 and row["step_delta"] > 0 and min(fold_d) > -1.0)
        row["kept"] = keep
        ledger.append(row)
        if keep:
            stack_scores, stack_mean, cum = scores, row["mean_ocf"], row["cum_delta_vs_shipped"]
    else:
        ledger.append(
            dict(
                lever="L2a_bin3_window",
                task="T2",
                folds=4,
                kept=False,
                skipped=True,
                reason="r_split(bin3)<=0.005",
                mean_ocf=stack_mean,
                step_delta=0.0,
                cum_delta_vs_shipped=cum,
                z_glyph=0.0,
            )
        )

    for name, reason in [
        ("L2b_preonset", "T3-only; deferred"),
        ("L2c_g16_kernel", "skipped in torch-free sprint (Fold-0 probe deferred)"),
        ("L3a_task1_cov_pool", "T3 needs episodes; torch broken"),
        ("L3b_pre_sinkhorn", "needs L_other; torch/retriever unavailable"),
        ("L3b_post_sinkhorn", "needs full P matrix"),
    ]:
        ledger.append(
            dict(
                lever=name,
                task="T3" if name.startswith("L3") or name == "L2b_preonset" else "T2",
                folds=2 if name.startswith("L3") or name == "L2b_preonset" else 4,
                kept=False,
                skipped=True,
                reason=reason,
                mean_ocf=SHIP_T3 if name.startswith("L3") or name == "L2b_preonset" else stack_mean,
                step_delta=0.0,
                cum_delta_vs_shipped=0.0 if name.startswith("L3") or name == "L2b_preonset" else cum,
                z_glyph=0.0,
            )
        )

    # T3 base parity from artifacts
    t3_scores = {}
    for f in (0, 1):
        for mouse in ("mice1", "mice2"):
            z = np.load(ROOT / "runs/exp70_union_reranker" / f"f{f}_{mouse}.npz")
            t3_scores[(f, mouse)] = z["score"].astype(np.float64)
    t3_mean = float(
        np.mean([0.5 * (t3_scores[(f, "mice1")].mean() + t3_scores[(f, "mice2")].mean()) for f in (0, 1)])
    )
    ledger.insert(
        2,
        dict(
            lever="exp70_base",
            task="T3",
            folds=2,
            m1_ocf=float(np.mean([t3_scores[(f, "mice1")].mean() for f in (0, 1)])),
            m2_ocf=float(np.mean([t3_scores[(f, "mice2")].mean() for f in (0, 1)])),
            mean_ocf=t3_mean,
            step_delta=0.0,
            cum_delta_vs_shipped=t3_mean - SHIP_T3,
            z_glyph=0.0,
            kept=True,
        ),
    )

    # Final per-day for T2 stack vs base/dead means
    per_day = {}
    for f, d in FOLD_HELD.items():
        per_day[d] = {
            "stack": {
                "m1": float(stack_scores[(f, "mice1")].mean()),
                "m2": float(stack_scores[(f, "mice2")].mean()),
                "mean": float(0.5 * (stack_scores[(f, "mice1")].mean() + stack_scores[(f, "mice2")].mean())),
            },
            "exp76_base": {
                "m1": float(base_scores[(f, "mice1")].mean()),
                "m2": float(base_scores[(f, "mice2")].mean()),
                "mean": float(0.5 * (base_scores[(f, "mice1")].mean() + base_scores[(f, "mice2")].mean())),
            },
            "exp76_dead_p0.25_mean_only": mean_dead,
        }

    # Stack cum ΔT2 relative to shipped base; optional credit dead if we didn't beat dead
    cum_t2 = stack_mean - SHIP_T2
    # If stack is on base and dead is higher, report both
    cum_t3 = t3_mean - SHIP_T3
    implied = (cum_t2 + cum_t3) / 3.0

    report = dict(
        experiment="EXP95A_CORE_MATH",
        ALLOW_KAGGLE_SUBMIT=False,
        wall_s=round(time.time() - t0, 2),
        note="torch-free path: L1/L2a on exp76_base via refuse; dead from EXP91; T3 levers skipped",
        preflight={
            "cov_view": pre["cov_view"],
            "cov_score_time": pre["cov_score_time"],
            "corrected_counts_locked": pre["corrected_counts_locked"],
            "rsplit_bins_0_12": {m: pre["rsplit"][m]["r_split_bins_0_12"] for m in pre["rsplit"]},
            "bin3_gate": pre["bin3_gate_L2a"],
        },
        ledger=ledger,
        per_day_t2_final=per_day,
        kept_hooks={"beta_drift": kept_hooks.beta_drift, "beta_target_within": kept_hooks.beta_target_within},
        cum_delta_t2=cum_t2,
        cum_delta_t3=cum_t3,
        implied_live_lb_delta=implied,
        implied_live_lb=LB + implied,
        recommendation_exp95b=(
            "Repair local torch, then re-run L1 on dead_p0.25 + L3 T3 levers. "
            "EXP95B Matcher day-drift alignment is the priority if cum_ΔT2 < +0.5. "
            "CUDA V1-Twin still blocked by Mac MPS gate."
        ),
    )
    save("REPORT_exp95a.json", report)

    print("\n=== STEP0 ===")
    print(pre["cov_view"])
    print(pre["corrected_counts_locked"])
    for m in ("mice1", "mice2"):
        print(m, [round(x, 4) for x in pre["rsplit"][m]["r_split_bins_0_12"]])
    print("\n=== LEDGER ===")
    print(f"{'lever':28} {'task':4} {'mean':7} {'stepΔ':8} {'cumΔ':8} {'z':7} kept")
    for r in ledger:
        print(
            f"{str(r['lever'])[:28]:28} {r.get('task','?'):4} "
            f"{float(r.get('mean_ocf') or 0):7.3f} {float(r.get('step_delta') or 0):+8.3f} "
            f"{float(r.get('cum_delta_vs_shipped') or 0):+8.3f} {float(r.get('z_glyph') or 0):7.2f} {r.get('kept')}"
        )
    print("\n=== PER-DAY ===")
    for d, v in per_day.items():
        print(f"{d}: stack={v['stack']['mean']:.3f} base={v['exp76_base']['mean']:.3f}")
    print(f"\nImplied LB Δ={implied:+.4f} → {LB+implied:.5f}")
    print(report["recommendation_exp95b"])
    print("STOP ALLOW_KAGGLE_SUBMIT=False")
    log(f"done {report['wall_s']}s")


if __name__ == "__main__":
    main()
