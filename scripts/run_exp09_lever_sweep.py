#!/usr/bin/env python3
"""Best-practice inductive lever sweep on FULL folds (no n≤400, no TD).

Runs salvage candidates from forensic:
  - H4_Residual_dPCA_NoiseWhiten @ S3
  - H3_CSLS_Hubness_Debias @ S3
  - H5_S2_RepeatSNR_MultiWindow @ S2

Compares per-(task,mouse) and task means vs CHAMPION.json slots / floors.
ALLOW_KAGGLE_SUBMIT=False. Does not package/submit.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COPYFILE_DISABLE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["FULL_FOLD"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.autoresearch.champion import AR, FLOORS, load_champion  # noqa: E402
from siclink.autoresearch.closed_set_cv import two_fold_eval  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp09_lever_sweep"
OUT.mkdir(parents=True, exist_ok=True)

# Best-practice queue: inductive specialists, full_fold, known salvage cfgs
QUEUE = [
    {
        "name": "H5_S2",
        "hyp": "H5_S2_RepeatSNR_MultiWindow",
        "cfg": {
            "huber": True,
            "beta": 0.35,
            "tau": 0.5,
            "top_m": 32,
            "only_tasks": ["S2"],
            "full_fold": True,
        },
        "task": "S2",
    },
    {
        "name": "H3_S3",
        "hyp": "H3_CSLS_Hubness_Debias",
        "cfg": {
            "beta": 0.75,
            "tau": 0.75,
            "top_m": 32,
            "only_tasks": ["S3"],
            "full_fold": True,
            "huber": True,
        },
        "task": "S3",
    },
]


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def paired_z(mean_new: float, mean_old: float, fold_spread: float) -> float:
    se = max(fold_spread / 1.41421356237, 1e-3)
    return (mean_new - mean_old) / se


def champion_baseline(champ: dict, task: str) -> float:
    old = float(FLOORS[task])
    tw = (champ.get("task_means") or {}).get(task)
    if tw is not None:
        old = max(old, float(tw))
    for mouse in ("mice1", "mice2"):
        slot = (champ.get("slots") or {}).get(f"{task}/{mouse}") or {}
        if slot.get("ocf_2fold") is not None:
            old = max(old, float(slot["ocf_2fold"]))
    return old


def per_mouse_means(cv: dict, task: str) -> dict:
    out = {}
    for mouse in ("mice1", "mice2"):
        vals = []
        for fold in ("fold0", "fold1"):
            pm = cv["folds"][fold]["per_mouse"][f"{mouse}/{task}"]
            assert int(pm["n"]) == (7224 if task == "S3" else 2408 if task == "S2" else 340)
            assert pm.get("full_fold") is True
            vals.append(float(pm["ocf"]))
        out[mouse] = {
            "fold0": vals[0],
            "fold1": vals[1],
            "mean": 0.5 * (vals[0] + vals[1]),
            "delta_folds": abs(vals[0] - vals[1]),
        }
    return out


def score_job(job: dict, cv: dict, champ: dict) -> dict:
    task = job["task"]
    tf = cv["two_fold"][task]
    old = champion_baseline(champ, task)
    mean, f0, f1 = float(tf["mean"]), float(tf["fold0"]), float(tf["fold1"])
    delta = mean - old
    z = paired_z(mean, old, float(tf["delta_folds"]))
    ff0, ff1 = FLOORS["fold0"][task], FLOORS["fold1"][task]
    pm = per_mouse_means(cv, task)
    # task-level AGENTS full-refit gate
    task_pass = bool(delta >= 0.30 and z >= 2.5 and f0 >= ff0 - 0.15 and f1 >= ff1 - 0.15)
    # per-mouse soft splice: beat floor slot by +0.30 with z≥2.0 and both folds ≥ floor_fold-0.15
    splice = {}
    for mouse, v in pm.items():
        slot_old = float(
            ((champ.get("slots") or {}).get(f"{task}/{mouse}") or {}).get("ocf_2fold")
            or FLOORS[task]
        )
        d = v["mean"] - slot_old
        zz = paired_z(v["mean"], slot_old, v["delta_folds"])
        ok = (
            d >= 0.30
            and zz >= 2.0
            and v["fold0"] >= ff0 - 0.15
            and v["fold1"] >= ff1 - 0.15
        )
        splice[mouse] = {
            "mean": v["mean"],
            "old": slot_old,
            "delta": d,
            "z": zz,
            "fold0": v["fold0"],
            "fold1": v["fold1"],
            "pass_splice": bool(ok),
        }
    return {
        "name": job["name"],
        "hyp": job["hyp"],
        "task": task,
        "mean": mean,
        "old": old,
        "delta": delta,
        "z": z,
        "fold0": f0,
        "fold1": f1,
        "pass_task_refit": task_pass,
        "per_mouse": pm,
        "splice": splice,
        "any_splice": any(s["pass_splice"] for s in splice.values()),
    }


def main() -> int:
    champ = load_champion()
    summary = {"jobs": [], "allow_kaggle_submit": False, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    best = None
    for job in QUEUE:
        log(f"=== {job['name']} {job['hyp']} task={job['task']} ===")
        t0 = time.perf_counter()
        try:
            cv = two_fold_eval(job["hyp"], job["cfg"], epochs=8)
        except Exception as e:
            log(f"FAIL {job['name']}: {e}")
            summary["jobs"].append({"name": job["name"], "error": str(e)})
            (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
            continue
        (OUT / f"cv_{job['name']}.json").write_text(json.dumps(cv, indent=2, default=str))
        scored = score_job(job, cv, champ)
        scored["elapsed_sec"] = time.perf_counter() - t0
        summary["jobs"].append(scored)
        log(
            f"{job['name']} mean={scored['mean']:.3f} old={scored['old']:.3f} "
            f"Δ={scored['delta']:+.3f} z={scored['z']:.2f} "
            f"task_pass={scored['pass_task_refit']} splice={scored['any_splice']}"
        )
        for m, s in scored["splice"].items():
            log(
                f"  splice {m}: mean={s['mean']:.3f} Δ={s['delta']:+.3f} z={s['z']:.2f} "
                f"pass={s['pass_splice']}"
            )
        # rank by task delta then splice count
        rank = (
            int(scored["pass_task_refit"]) * 100
            + int(scored["any_splice"]) * 10
            + scored["delta"]
        )
        if best is None or rank > best[0]:
            best = (rank, scored)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    summary["best"] = best[1] if best else None
    summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    if best and (best[1]["pass_task_refit"] or best[1]["any_splice"]):
        log(f"BEST_OK {best[1]['name']} — eligible for IND splice/refit")
        return 0
    log("NO_LEVER_CLEARED — keep exp09 champion package")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
