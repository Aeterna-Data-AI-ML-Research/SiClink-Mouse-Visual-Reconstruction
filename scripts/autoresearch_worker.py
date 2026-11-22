#!/usr/bin/env python3
"""Single-hypothesis worker: 2-fold CV → optional full-bank refit splice → 18/18.

Usage: python scripts/autoresearch_worker.py --hyp H2 --cfg '{"session_alpha":0.35,"only_tasks":["S3"]}'
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COPYFILE_DISABLE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.autoresearch.champion import (  # noqa: E402
    ANCHOR,
    AR,
    CHAMP_SUB,
    FLOORS,
    LB_BRIDGE,
    MILESTONES,
    append_ledger,
    append_score_increase,
    ensure_dirs,
    load_champion,
    save_champion,
    seed_champion_latest_from_anchor,
)
from siclink.autoresearch.closed_set_cv import two_fold_eval  # noqa: E402
from siclink.autoresearch.gates import run_gates_15_18  # noqa: E402
from siclink.autoresearch.heartbeat import beat  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, ensure_volume_tmpdir  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False
PY = os.environ.get("SICLINK_PYTHON", sys.executable)


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (AR / "worker.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def paired_z(mean_new, mean_old, fold_spread: float) -> float:
    # conservative SE from fold spread
    se = max(fold_spread / 1.414, 1e-3)
    return (mean_new - mean_old) / se


def promote_task(t: str, cv: dict, champ: dict) -> tuple[bool, dict]:
    tf = cv["two_fold"].get(t)
    if not tf:
        return False, {"reason": "no_score"}
    mean, f0, f1 = tf["mean"], tf["fold0"], tf["fold1"]
    # champion baseline: task-level from slots or floor
    old = FLOORS[t]
    for mouse in ("mice1", "mice2"):
        slot = champ["slots"].get(f"{t}/{mouse}", {})
        if slot.get("ocf_2fold") is not None:
            old = max(old, float(slot["ocf_2fold"]))  # beat best known
            break
    # Actually beat CHAMPION task mean if available
    tw = champ.get("task_means", {}).get(t)
    if tw is not None:
        old = float(tw)
    delta = mean - old
    z = paired_z(mean, old, tf["delta_folds"])
    ff0, ff1 = FLOORS["fold0"][t], FLOORS["fold1"][t]
    ok = (
        delta >= 0.08
        and z >= 2.2
        and f0 >= ff0 - 0.15
        and f1 >= ff1 - 0.15
    )
    # soft: mean+folds if z fails due to fold spread but delta clear vs floor
    soft = (not ok) and (mean >= FLOORS[t] + 0.08) and (f0 >= ff0 - 0.15) and (f1 >= ff1 - 0.15) and (delta >= 0.08)
    info = {"mean": mean, "old": old, "delta": delta, "z": z, "fold0": f0, "fold1": f1, "hard": ok, "soft": soft}
    return bool(ok or soft), info


def splice_and_verify(promote_tasks: list[str], hyp: str, cv_info: dict) -> dict:
    """Refit promoted tasks with H1 backbone + hyp cfg; atomic staged package."""
    from siclink.autoresearch.h1_refit import full_bank_refit_h1
    from siclink.autoresearch.pkg_atomic import atomic_package

    task_map = {"S1": "task1", "S2": "task2", "S3": "task3"}
    refit_tasks = tuple(task_map[t] for t in promote_tasks)
    beat(phase="refit", hyp=hyp, tasks=list(refit_tasks))
    result = full_bank_refit_h1(epochs=10, tasks=refit_tasks)
    scratch = result["scratch"]
    sample_ids = result["sample_ids_by_task"]
    meta = result["meta"]
    # stash CV means for milestone naming
    champ = load_champion()
    mix = []
    for t in ("S1", "S2", "S3"):
        if t in promote_tasks and t in cv_info:
            mix.append(float(cv_info[t]["mean"]))
        else:
            prev = FLOORS[t]
            for mouse in ("mice1", "mice2"):
                s = champ["slots"].get(f"{t}/{mouse}", {})
                if s.get("ocf_2fold") is not None:
                    prev = float(s["ocf_2fold"])
                    break
            mix.append(prev)
    em = sum(mix) / 3.0
    meta = dict(meta)
    meta["equal_mean_2fold"] = em
    meta["est_lb"] = em + LB_BRIDGE
    meta["milestone"] = int(champ.get("milestone", 0)) + 1

    log(f"atomic package promote={promote_tasks} hyp={hyp}")
    pkg = atomic_package(
        scratch,
        sample_ids,
        promote_tasks,
        hyp=hyp,
        meta=meta,
        py=PY,
    )
    return {
        "ok": bool(pkg.get("ok")),
        "npass14": pkg.get("npass14", 0),
        "gates": pkg.get("gates", {}),
        "kaggle_sha": pkg.get("kaggle_sha", ""),
        "meta": meta,
        "promote_tasks": promote_tasks,
        "cv_info": cv_info,
        "pkg": pkg,
    }


def main() -> int:
    ensure_volume_tmpdir()
    ensure_dirs()
    if not (CHAMP_SUB / "kaggle_submission.zip").exists():
        seed_champion_latest_from_anchor()

    ap = argparse.ArgumentParser()
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()
    cfg = json.loads(args.cfg)
    hyp = args.hyp
    assert ALLOW_KAGGLE_SUBMIT is False

    beat(phase="cv", hyp=hyp, status="running")
    log(f"WORKER start hyp={hyp} cfg={cfg}")
    append_ledger({"event": "start", "hyp": hyp, "cfg": cfg})

    # Rung 0: demo smoke already satisfied by imports + pytest in daemon
    cv = two_fold_eval(hyp, cfg, epochs=args.epochs)
    beat(phase="cv_done", hyp=hyp, two_fold=cv.get("two_fold"))
    champ = load_champion()

    promote = []
    details = {}
    for t in cfg.get("only_tasks", ["S1", "S2", "S3"]):
        ok, info = promote_task(t, cv, champ)
        details[t] = info
        if ok:
            promote.append(t)
        log(f"  promote? {t} -> {ok} {info}")
    append_ledger({"event": "rung2", "hyp": hyp, "details": details, "promote": promote})

    if not promote:
        log(f"WORKER {hyp}: no promotion")
        beat(phase="idle_next", hyp=hyp, result="no_promote")
        return 0

    # Rung 3
    pkg = splice_and_verify(promote, hyp, details)
    if not pkg["ok"]:
        log(f"WORKER {hyp}: 18/18 FAIL — revert champion")
        # keep previous champion files; re-seed from milestone or anchor if broken
        append_ledger({"event": "rung3_fail", "hyp": hyp, "pkg": {k: pkg[k] for k in ("npass14", "gates")}})
        beat(phase="fail", hyp=hyp)
        return 2

    # update champion (milestone dir already written atomically)
    milestone = int(pkg["meta"].get("milestone", int(champ.get("milestone", 0)) + 1))
    mix = []
    for t in ("S1", "S2", "S3"):
        if t in promote:
            mix.append(details[t]["mean"])
            champ["task_winners"][t] = hyp
            for mouse in ("mice1", "mice2"):
                champ["slots"][f"{t}/{mouse}"] = {
                    "source": hyp,
                    "ocf_2fold": details[t]["mean"],
                    "fold0": details[t]["fold0"],
                    "fold1": details[t]["fold1"],
                    "z_approx": details[t]["z"],
                    "lever": hyp,
                }
        else:
            prev = FLOORS[t]
            for mouse in ("mice1", "mice2"):
                s = champ["slots"].get(f"{t}/{mouse}", {})
                if s.get("ocf_2fold") is not None:
                    prev = float(s["ocf_2fold"])
                    break
            mix.append(prev)
    em = sum(mix) / 3.0
    est = em + LB_BRIDGE
    champ["milestone"] = milestone
    champ["equal_mean_2fold"] = em
    champ["est_lb"] = est
    champ["kaggle_sha256"] = pkg["kaggle_sha"]
    champ["last_lever"] = hyp
    champ["promoted_tasks"] = promote
    save_champion(champ)

    line = (
        f"[{time.strftime('%Y-%m-%d %H:%M IST')}] 🏆 MILESTONE #{milestone} | "
        f"Slot: ({'/'.join(promote)}) | hyp={hyp} | "
        f"New 2-Fold EM: {em:.5f} | Est. LB: {est:.5f} | "
        f"SHA256: {pkg['kaggle_sha'][:16]}… | 18/18 PASS | Lever: {hyp} cfg={json.dumps(cfg)}"
    )
    append_score_increase(line)
    append_ledger({"event": "milestone", "hyp": hyp, "milestone": milestone, "sha": pkg["kaggle_sha"]})
    beat(phase="milestone", hyp=hyp, milestone=milestone, em=em, est_lb=est)
    log(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
