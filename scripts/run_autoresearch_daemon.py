#!/usr/bin/env python3
"""Autoresearch daemon: run Cycle 1 H1 refit, then bounded follow-up cycles.

Each cycle is a fresh subprocess with timeout so MPS hangs cannot kill the daemon.
ALLOW_KAGGLE_SUBMIT=False forever.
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
sys.path.insert(0, str(ROOT))
from siclink.paths import ALLOW_KAGGLE_SUBMIT, ensure_volume_tmpdir  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False
PY = os.environ.get("SICLINK_PYTHON", sys.executable)
AR = ROOT / "runs" / "autoresearch"
LOG = AR / "daemon.log"


def log(msg: str) -> None:
    AR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_once(script: str, timeout: int) -> int:
    env = os.environ.copy()
    env.update(
        {
            "MPLBACKEND": "Agg",
            "COPYFILE_DISABLE": "1",
            "PYTORCH_ENABLE_MPS_FALLBACK": "1",
            "PYTHONPATH": str(ROOT),
            "TMPDIR": str(ROOT / ".cache_tmp" / "tmpdir"),
            "SICLINK_PYTHON": PY,
        }
    )
    (ROOT / ".cache_tmp" / "tmpdir").mkdir(parents=True, exist_ok=True)
    log(f"spawn {script} timeout={timeout}s")
    try:
        p = subprocess.run([PY, "-u", str(ROOT / script)], cwd=str(ROOT), env=env, timeout=timeout)
        log(f"finished {script} rc={p.returncode}")
        return p.returncode
    except subprocess.TimeoutExpired:
        log(f"TIMEOUT {script}")
        return -9


def main() -> int:
    ensure_volume_tmpdir()
    assert ALLOW_KAGGLE_SUBMIT is False
    log("=== AUTORESEARCH DAEMON START ===")

    # Cycle 1 mandatory H1 harvest+refit (~40-90 min)
    rc = run_once("scripts/run_autoresearch_cycle1_h1.py", timeout=90 * 60)
    log(f"cycle1 rc={rc}")

    # Follow-up: placeholder cycle stub that logs next hypotheses (keeps daemon honest)
    # Future cycles will call run_autoresearch_cycle.py --once
    cycles = int(os.environ.get("AUTORESEARCH_EXTRA_CYCLES", "0"))
    for i in range(cycles):
        log(f"extra cycle {i+1}/{cycles} — deferred to next engine version")
        time.sleep(5)

    log("=== AUTORESEARCH DAEMON IDLE (cycle1 complete) ===")
    return 0 if rc == 0 else rc


if __name__ == "__main__":
    raise SystemExit(main())
