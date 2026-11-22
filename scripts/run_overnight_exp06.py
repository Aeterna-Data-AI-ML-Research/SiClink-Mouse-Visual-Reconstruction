#!/usr/bin/env python3
"""Orchestrator: exp06 overnight hypothesis tournament as checkpointed subprocesses.

Never submits. Never edits sources/**.
Each stage is a separate Python process so MPS + fork never share an address space.
Launch via:
  caffeinate -dimsu env ... SICLINK_PYTHON=... python scripts/run_overnight_exp06.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COPYFILE_DISABLE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

ROOT = Path(__file__).resolve().parents[1]
STAGE_DIR = ROOT / "scripts" / "exp06_overnight"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(STAGE_DIR))

from _common import (  # noqa: E402
    OUT,
    dump_json,
    log,
    setup,
    update_state,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

PY = os.environ.get("SICLINK_PYTHON", sys.executable)
CAPS = {"0": 20 * 60, "1": 45 * 60, "2": 150 * 60, "3": 40 * 60}
STAGES = [
    ("0", STAGE_DIR / "stage0_bank.py"),
    ("1", STAGE_DIR / "stage1_tournament.py"),
    ("2", STAGE_DIR / "stage2_forward.py"),
    ("3", STAGE_DIR / "stage3_package.py"),
]


def run_stage(name: str, script: Path, timeout: float) -> dict:
    log(f"ORCH spawn stage {name} timeout={timeout:.0f}s script={script.name}")
    update_state(orch_stage=name, orch_status="running")
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["COPYFILE_DISABLE"] = "1"
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    env["TMPDIR"] = str(ROOT / ".cache_tmp" / "tmpdir")
    (ROOT / ".cache_tmp" / "tmpdir").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [PY, "-u", str(script)],
            cwd=str(ROOT),
            env=env,
            timeout=timeout,
        )
        rc = proc.returncode
        err = None
    except subprocess.TimeoutExpired:
        rc = -9
        err = f"TIMEOUT after {timeout}s"
        log(f"ORCH stage {name} TIMEOUT")
    except Exception as e:
        rc = -1
        err = str(e)
        log(f"ORCH stage {name} EXCEPTION {e}")
    elapsed = time.perf_counter() - t0
    result = {"stage": name, "rc": rc, "elapsed_sec": elapsed, "error": err}
    dump_json(OUT / f"orch_stage{name}.json", result)
    update_state(**{f"orch_stage{name}": result})
    log(f"ORCH stage {name} finished rc={rc} elapsed={elapsed:.1f}s")
    return result


def main() -> int:
    setup()
    assert ALLOW_KAGGLE_SUBMIT is False
    OUT.mkdir(parents=True, exist_ok=True)
    log("=" * 60)
    log(f"exp06 overnight ORCH start py={PY}")
    update_state(status="running", t0=time.strftime("%Y-%m-%d %H:%M:%S"), py=PY)

    results = {}
    for name, script in STAGES:
        if not script.exists():
            log(f"MISSING {script}")
            results[name] = {"rc": -2, "error": "missing script"}
            continue
        results[name] = run_stage(name, script, CAPS[name])
        if name != "3" and results[name]["rc"] not in (0,):
            log(f"ORCH stage {name} non-zero — continuing (fault tolerant)")

    if results.get("3", {}).get("rc") != 0:
        log("ORCH retry Stage 3 once for morning package")
        results["3_retry"] = run_stage("3", STAGE_DIR / "stage3_package.py", CAPS["3"])

    update_state(status="done", results=results, t1=time.strftime("%Y-%m-%d %H:%M:%S"))
    log("ORCH complete")
    brief = OUT / "MORNING_BRIEF.md"
    if brief.exists():
        print(brief.read_text(encoding="utf-8")[:2000], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
