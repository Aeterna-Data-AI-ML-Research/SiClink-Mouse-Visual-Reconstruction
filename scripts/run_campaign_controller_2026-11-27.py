#!/usr/bin/env python3
"""BCI campaign controller — MPS temporal pilot → Codex → expand or finalize→submit.

Deadlines from LAUNCH_RECEIPT. No pod create. Fallback a01c8923 protected.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "campaign_submit_2026-11-27"
PY = "/Users/mz/.venvs/siclink/bin/python"
LAUNCH = datetime.fromisoformat("2026-11-27T05:06:46+00:00")
RESEARCH_CUTOFF = datetime.fromisoformat("2026-11-27T10:06:46+00:00")
SUBMIT_DEADLINE = datetime.fromisoformat("2026-11-27T11:00:00+00:00")
FALLBACK_SHA = "a01c8923d7f6bf2c9ff15ab68722426f6eced47ef73bb95f0f8db92399907ff5"
FALLBACK = ROOT / "submissions" / "exp16_rc5_sk_s2" / "kaggle_submission.zip"


def now():
    return datetime.now(timezone.utc)


def hb(active, next_action, extra=None):
    d = {
        "campaign": "submit_2026-11-27",
        "utc": now().isoformat(timespec="seconds"),
        "active": active,
        "next_action": next_action,
        "seconds_to_research_cutoff": int((RESEARCH_CUTOFF - now()).total_seconds()),
        "seconds_to_submit_deadline": int((SUBMIT_DEADLINE - now()).total_seconds()),
        "pod": None,
        "compute": "mps",
        "fallback_sha": FALLBACK_SHA,
        "codex_calls_used": int((RUN / "codex_calls.txt").read_text()) if (RUN / "codex_calls.txt").exists() else 0,
    }
    if extra:
        d.update(extra)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "heartbeat.json").write_text(json.dumps(d, indent=2))
    with (RUN / "heartbeat.log").open("a") as f:
        f.write(f"{d['utc']} active={active} next={next_action}\n")


def run_job(name, cmd, timeout_s):
    logp = RUN / "logs" / f"{name}.log"
    logp.parent.mkdir(parents=True, exist_ok=True)
    hb(name, f"running {name}")
    with logp.open("w") as f:
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    (RUN / "active_pid.txt").write_text(str(p.pid))
    try:
        rc = p.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        p.kill()
        rc = -9
    (RUN / "active_pid.txt").unlink(missing_ok=True)
    return rc


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "logs").mkdir(exist_ok=True)
    if not (RUN / "codex_calls.txt").exists():
        (RUN / "codex_calls.txt").write_text("0")
    hb(None, "start")
    assert FALLBACK.exists()
    # 1) Pilot
    if now() >= RESEARCH_CUTOFF:
        (RUN / "NEXT.json").write_text(json.dumps({"action": "FINALIZE_FALLBACK", "reason": "past_cutoff"}))
        return 0
    rc = run_job(
        "d8_pilot",
        ["caffeinate", "-dims", PY, "-u", "scripts/run_d8_temporal_pilot_f0_mice1.py"],
        timeout_s=7200,
    )
    summary_p = ROOT / "runs" / "d8_temporal_pilot_f0_mice1" / "summary.json"
    (RUN / "pilot_exit.json").write_text(json.dumps({"rc": rc, "summary_exists": summary_p.exists()}))
    if not summary_p.exists():
        (RUN / "NEXT.json").write_text(json.dumps({"action": "FINALIZE_FALLBACK", "reason": "pilot_failed"}))
        hb(None, "finalize_fallback_pilot_fail")
        return 1
    s = json.loads(summary_p.read_text())
    if s.get("expand") and now() < RESEARCH_CUTOFF - timedelta(hours=2):
        (RUN / "NEXT.json").write_text(
            json.dumps({"action": "FULL_2FOLD", "leading_arm": s.get("leading_arm"), "pilot": s}, indent=2)
        )
        hb(None, "await_full_2fold_or_codex")
    else:
        (RUN / "NEXT.json").write_text(
            json.dumps({"action": "FINALIZE_FALLBACK", "reason": "pilot_no_expand_or_time", "pilot": s}, indent=2)
        )
        hb(None, "finalize_fallback")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
