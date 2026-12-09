"""Overnight orchestrator 2026-12-08: EXP161 then EXP162 (Codex slate).

Writes runs/overnight_2026-12-08/REPORT.md when finished.
ALLOW_KAGGLE_SUBMIT stays False. No packaging.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "overnight_2026-12-08"
PY = "/Users/mz/.venvs/siclink/bin/python"
ENV = {
    **os.environ,
    "COPYFILE_DISABLE": "1",
    "MPLBACKEND": "Agg",
    "PYTHONUNBUFFERED": "1",
    "OMP_NUM_THREADS": "4",
    "LOKY_MAX_CPU_COUNT": "8",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}|overnight] {msg}", flush=True)


def run_exp(script: str, fold: int, log_name: str) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    logf = OUT / log_name
    env = {**ENV, "FOLD": str(fold)}
    log(f"START {script} FOLD={fold}")
    t0 = time.time()
    with open(logf, "w") as f:
        proc = subprocess.run([PY, str(ROOT / "scripts" / script)], cwd=str(ROOT), env=env,
                              stdout=f, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    exp = script.replace("run_", "").replace(".py", "")
    # locate REPORT
    candidates = list((ROOT / "runs").glob(f"**/{exp}*/f{fold}/REPORT.json"))
    if not candidates:
        # naming: exp161_t2_factor_view
        stem = script.replace("run_", "").replace(".py", "")
        candidates = list((ROOT / "runs").glob(f"{stem}/f{fold}/REPORT.json"))
    report = {}
    if candidates:
        report = json.loads(candidates[0].read_text())
    report["_orchestrator"] = {"script": script, "fold": fold, "rc": proc.returncode, "wall_s": wall, "log": str(logf)}
    log(f"DONE {script} rc={proc.returncode} verdict={report.get('verdict')} wall={wall:.0f}s")
    return report


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = []
    # EXP161 fold 0
    r161 = run_exp("run_exp161_t2_factor_view.py", 0, "exp161_f0.log")
    results.append(r161)
    if r161.get("verdict") == "PASS_TO_FOLD1":
        results.append(run_exp("run_exp161_t2_factor_view.py", 1, "exp161_f1.log"))
    # EXP162 fold 0 (solo MPS)
    r162 = run_exp("run_exp162_t2_temporal_ssl.py", 0, "exp162_f0.log")
    results.append(r162)
    if r162.get("verdict") == "PASS_TO_FOLD1":
        results.append(run_exp("run_exp162_t2_temporal_ssl.py", 1, "exp162_f1.log"))

    summary = {
        "ALLOW_KAGGLE_SUBMIT": False,
        "consult": str(ROOT / ".cache_tmp/overnight_2026-12-08_consult/answer.md"),
        "wall_s": time.time() - t0,
        "results": [
            {
                "script": r.get("_orchestrator", {}).get("script"),
                "fold": r.get("fold", r.get("_orchestrator", {}).get("fold")),
                "verdict": r.get("verdict"),
                "alpha_star": r.get("alpha_star"),
                "inner": r.get("inner") or r.get("inner_mask"),
                "outer_mean": (r.get("outer") or {}).get("mean_gain"),
                "z": ((r.get("outer") or {}).get("paired_bootstrap") or {}).get("z"),
            }
            for r in results
        ],
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2, default=float))

    lines = [
        "# Overnight research 2026-12-08",
        "",
        f"Wall: {summary['wall_s']/3600:.2f} h. `ALLOW_KAGGLE_SUBMIT=False`. No packaging.",
        "",
        "Consult: `.cache_tmp/overnight_2026-12-08_consult/answer.md` (EXP161 factor view, EXP162 temporal SSL).",
        "",
        "| Exp | Fold | Verdict | Notes |",
        "|---|---|---|---|",
    ]
    for row in summary["results"]:
        notes = f"α*={row.get('alpha_star')}"
        if row.get("outer_mean") is not None:
            notes += f", outer {row['outer_mean']:+.3f}, z={row.get('z')}"
        lines.append(f"| {row.get('script')} | {row.get('fold')} | **{row.get('verdict')}** | {notes} |")
    any_pass = any(r.get("verdict") in ("PASS_TO_FOLD1", "PASS_TO_CONFIRM") for r in results)
    lines += [
        "",
        "## Bottom line",
        "",
        ("At least one arm cleared a fold gate — see SUMMARY.json before any packaging."
         if any_pass else
         "No arm cleared locked gates. Shipped EXP121 stack stands. No Kaggle submit."),
        "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(lines) + "\n")
    log(f"OVERNIGHT COMPLETE → {OUT / 'REPORT.md'}")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
