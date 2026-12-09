"""Deep overnight orchestrator 2026-12-08: EXP163 → EXP164 → EXP165.

Codex slate (~6.5–10 h). Crash/stall restart once per arm from checkpoints.
ALLOW_KAGGLE_SUBMIT=False. No packaging.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "overnight_deep_2026-12-08"
PY = "/Users/mz/.venvs/siclink/bin/python"
STALL_SEC = 600  # 10 min heartbeat stall
ENV = {
    **os.environ,
    "COPYFILE_DISABLE": "1",
    "MPLBACKEND": "Agg",
    "PYTHONUNBUFFERED": "1",
    "OMP_NUM_THREADS": "4",
    "LOKY_MAX_CPU_COUNT": "8",
}

ARMS = [
    ("run_exp163_t3_count_ll.py", "exp163_t3_count_ll", True),   # MPS
    ("run_exp164_t2_multiscale_gevp.py", "exp164_t2_multiscale_gevp", False),
    ("run_exp165_t3_full_gallery.py", "exp165_t3_full_gallery", True),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|deep-night] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "orchestrator.log", "a") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def read_report(stem: str, fold: int) -> dict:
    p = ROOT / "runs" / stem / f"f{fold}" / "REPORT.json"
    if p.exists():
        return json.loads(p.read_text())
    return {}


def heartbeat_age(stem: str, fold: int) -> float | None:
    hb = ROOT / "runs" / stem / f"f{fold}" / "heartbeat.json"
    if not hb.exists():
        return None
    try:
        t = json.loads(hb.read_text()).get("t")
        return time.time() - float(t) if t else None
    except Exception:
        return None


def run_arm(script: str, stem: str, fold: int, attempt: int) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    logf = OUT / f"{stem}_f{fold}_try{attempt}.log"
    env = {**ENV, "FOLD": str(fold)}
    log(f"START {script} FOLD={fold} attempt={attempt} log={logf.name}")
    t0 = time.time()
    with open(logf, "w") as f:
        proc = subprocess.Popen(
            [PY, str(ROOT / "scripts" / script)],
            cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            age = heartbeat_age(stem, fold)
            # only stall-check after 15 min runtime (startup can be quiet)
            if time.time() - t0 > 900 and age is not None and age > STALL_SEC:
                log(f"STALL {script}: heartbeat age={age:.0f}s — killing")
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except Exception:
                    proc.kill()
                try:
                    proc.wait(timeout=30)
                except Exception:
                    proc.kill()
                return {
                    "_orchestrator": {
                        "script": script, "fold": fold, "rc": -9,
                        "wall_s": time.time() - t0, "log": str(logf),
                        "stall": True, "attempt": attempt,
                    },
                    "verdict": "STALL",
                }
            time.sleep(30)
    wall = time.time() - t0
    report = read_report(stem, fold)
    report["_orchestrator"] = {
        "script": script, "fold": fold, "rc": proc.returncode,
        "wall_s": wall, "log": str(logf), "attempt": attempt,
    }
    log(f"DONE {script} rc={proc.returncode} verdict={report.get('verdict')} wall={wall/3600:.2f}h")
    return report


def run_with_retry(script: str, stem: str, fold: int) -> dict:
    r = run_arm(script, stem, fold, 1)
    bad = r.get("verdict") in ("STALL", None) or r.get("_orchestrator", {}).get("rc", 1) not in (0,)
    if bad and not (ROOT / "runs" / stem / f"f{fold}" / "REPORT.json").exists():
        log(f"RETRY once: {script} fold={fold}")
        r = run_arm(script, stem, fold, 2)
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = []
    for script, stem, _mps in ARMS:
        r0 = run_with_retry(script, stem, 0)
        results.append(r0)
        if r0.get("verdict") == "PASS_TO_FOLD1":
            results.append(run_with_retry(script, stem, 1))

    summary = {
        "ALLOW_KAGGLE_SUBMIT": False,
        "consult": str(ROOT / ".cache_tmp/overnight_deep_2026-12-08_consult/answer.md"),
        "wall_s": time.time() - t0,
        "results": [
            {
                "script": r.get("_orchestrator", {}).get("script"),
                "fold": r.get("fold", r.get("_orchestrator", {}).get("fold")),
                "verdict": r.get("verdict"),
                "alpha_star": r.get("alpha_star"),
                "wall_s": r.get("_orchestrator", {}).get("wall_s"),
                "outer_mean": (r.get("outer") or {}).get("mean_gain"),
                "z": ((r.get("outer") or {}).get("paired_bootstrap") or {}).get("z"),
            }
            for r in results
        ],
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=float))
    lines = [
        "# Deep overnight research 2026-12-08",
        "",
        f"Wall: {summary['wall_s']/3600:.2f} h. `ALLOW_KAGGLE_SUBMIT=False`. No packaging.",
        "",
        "Consult: `.cache_tmp/overnight_deep_2026-12-08_consult/answer.md` (EXP163–165).",
        "",
        "| Exp | Fold | Verdict | Wall | Notes |",
        "|---|---|---|---|---|",
    ]
    for r in summary["results"]:
        lines.append(
            f"| {r.get('script')} | {r.get('fold')} | **{r.get('verdict')}** | "
            f"{(r.get('wall_s') or 0)/3600:.2f}h | α*={r.get('alpha_star')} |"
        )
    lines += [
        "",
        "## Bottom line",
        "",
        "No packaging/submit. Shipped EXP121 stands unless a PASS_TO_FOLD1 arm clears fold1 gates.",
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines))
    log(f"OVERNIGHT COMPLETE wall={summary['wall_s']/3600:.2f}h → {OUT/'REPORT.md'}")


if __name__ == "__main__":
    main()
