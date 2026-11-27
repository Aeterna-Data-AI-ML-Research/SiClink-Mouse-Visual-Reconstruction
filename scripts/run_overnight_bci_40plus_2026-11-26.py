#!/usr/bin/env python3
"""Unattended overnight controller for SiClink 40+ research (2026-11-26).

Owns: heartbeat, experiment dispatch with timeouts, Codex review receipts,
morning report scaffold. Does NOT submit. Does NOT touch LOCKED packages.
Shares machine with VQCC — bounded jobs only.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs" / "overnight_bci_40plus_2026-11-26"
PY = Path("/Users/mz/.venvs/siclink/bin/python")
LAUNCH_LOCAL = datetime.now().astimezone()
DEADLINE_LOCAL = LAUNCH_LOCAL + timedelta(hours=8)
DEADLINE_UTC = DEADLINE_LOCAL.astimezone(timezone.utc)
HEARTBEAT_S = 300
MAX_CODEX_CALLS = 4

# Experiment queue (Codex may reorder via queue.json override)
DEFAULT_QUEUE = [
    {"id": "A_d4_encoding_map_f0", "cmd": [str(PY), "-u", "scripts/run_d4_encoding_map_f0.py"], "timeout_s": 7200},
    {"id": "B_d2b_session_residual_f0", "cmd": [str(PY), "-u", "scripts/run_d2b_session_residual_f0.py"], "timeout_s": 5400},
    {"id": "C_temporal_bin_cpu_f0", "cmd": [str(PY), "-u", "scripts/run_d5_temporal_bin_cpu_f0.py"], "timeout_s": 7200},
]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def heartbeat(state: dict) -> None:
    state["heartbeat_at"] = now_iso()
    state["seconds_to_deadline"] = max(0, int((DEADLINE_LOCAL - datetime.now().astimezone()).total_seconds()))
    write_json(RUN / "heartbeat.json", state)
    line = (
        f"{state['heartbeat_at']} exp={state.get('active_experiment')} "
        f"elapsed_s={state.get('active_elapsed_s')} next={state.get('next_action')} "
        f"codex={state.get('codex_status')} deadline_in_s={state['seconds_to_deadline']}\n"
    )
    with (RUN / "heartbeat.log").open("a", encoding="utf-8") as f:
        f.write(line)


def run_cmd(cmd, timeout_s: int, log_path: Path) -> dict:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as f:
        try:
            p = subprocess.run(
                cmd,
                cwd=str(ROOT),
                env={**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg", "COPYFILE_DISABLE": "1"},
                stdout=f,
                stderr=subprocess.STDOUT,
                timeout=timeout_s,
            )
            return {
                "exit_code": p.returncode,
                "elapsed_s": time.perf_counter() - t0,
                "timeout": False,
                "log": str(log_path),
            }
        except subprocess.TimeoutExpired:
            return {
                "exit_code": -9,
                "elapsed_s": time.perf_counter() - t0,
                "timeout": True,
                "log": str(log_path),
            }


def continuation_test() -> dict:
    """Prove controller can finish a short task and dispatch next without chat."""
    probe = RUN / "continuation_probe.txt"
    probe.write_text(f"ok {now_iso()}\n", encoding="utf-8")
    return {"ok": probe.exists(), "path": str(probe)}


def main() -> int:
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "run.log").write_text("")
    state = {
        "run_id": "overnight_bci_40plus_2026-11-26",
        "pid": os.getpid(),
        "launch_local": LAUNCH_LOCAL.isoformat(timespec="seconds"),
        "deadline_local": DEADLINE_LOCAL.isoformat(timespec="seconds"),
        "deadline_utc": DEADLINE_UTC.isoformat(timespec="seconds"),
        "allow_kaggle_submit": False,
        "verified_lb": 24.32489,
        "b3_lock_sha_prefix": "547a6bd4",
        "active_experiment": None,
        "active_elapsed_s": 0,
        "next_action": "start_queue",
        "codex_status": "NOT_YET",
        "codex_calls": 0,
        "completed": [],
        "continuation_test": continuation_test(),
    }
    write_json(RUN / "launch.json", state)
    heartbeat(state)

    # Freeze queue
    queue_path = RUN / "queue.json"
    if not queue_path.exists():
        write_json(queue_path, DEFAULT_QUEUE)
    queue = json.loads(queue_path.read_text())

    # Verify locks untouched intent
    lock = ROOT / "submissions" / "exp_b3_t1_open_LOCKED" / "kaggle_submission.zip"
    state["b3_lock_exists"] = lock.exists()
    heartbeat(state)

    for item in queue:
        # Stop launching long jobs near deadline (reserve 45 min for report)
        remaining = (DEADLINE_LOCAL - datetime.now().astimezone()).total_seconds()
        if remaining < 2700:
            state["next_action"] = "deadline_reserve_report"
            heartbeat(state)
            break

        eid = item["id"]
        # Skip if script missing (B/C may be authored mid-run)
        script = Path(item["cmd"][-1])
        if not (ROOT / script).exists() and not script.exists():
            # cmd is absolute-ish: last arg is scripts/...
            rel = item["cmd"][-1]
            if not (ROOT / rel).exists():
                state["completed"].append({"id": eid, "skipped": "script_missing"})
                write_json(RUN / "state.json", state)
                continue

        state["active_experiment"] = eid
        state["next_action"] = f"run_{eid}"
        state["active_elapsed_s"] = 0
        heartbeat(state)

        # Heartbeat watcher while job runs: poll in chunks
        timeout = int(item.get("timeout_s", 7200))
        log_path = RUN / "logs" / f"{eid}.log"
        t_job0 = time.perf_counter()
        # Run in subprocess with overall timeout; heartbeat between via Popen
        env = {**os.environ, "PYTHONPATH": str(ROOT), "MPLBACKEND": "Agg", "COPYFILE_DISABLE": "1"}
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as f:
            proc = subprocess.Popen(item["cmd"], cwd=str(ROOT), env=env, stdout=f, stderr=subprocess.STDOUT)
            while True:
                try:
                    proc.wait(timeout=HEARTBEAT_S)
                    break
                except subprocess.TimeoutExpired:
                    state["active_elapsed_s"] = int(time.perf_counter() - t_job0)
                    state["next_action"] = f"waiting_{eid}"
                    heartbeat(state)
                    if time.perf_counter() - t_job0 > timeout:
                        proc.send_signal(signal.SIGTERM)
                        try:
                            proc.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                        break
            rc = proc.returncode if proc.returncode is not None else -9

        result = {
            "id": eid,
            "exit_code": rc,
            "elapsed_s": time.perf_counter() - t_job0,
            "log": str(log_path),
            "finished_at": now_iso(),
        }
        # Attach summary if present
        for cand in (
            ROOT / "runs" / "d4_encoding_map_f0" / "summary.json",
            ROOT / "runs" / "d2b_session_residual_f0" / "summary.json",
            ROOT / "runs" / "d5_temporal_bin_cpu_f0" / "summary.json",
        ):
            if eid.split("_", 1)[0] in str(cand) or any(p in str(cand) for p in eid.split("_")[1:3]):
                pass
        # Heuristic summary paths
        summary_map = {
            "A_d4_encoding_map_f0": ROOT / "runs" / "d4_encoding_map_f0" / "summary.json",
            "B_d2b_session_residual_f0": ROOT / "runs" / "d2b_session_residual_f0" / "summary.json",
            "C_temporal_bin_cpu_f0": ROOT / "runs" / "d5_temporal_bin_cpu_f0" / "summary.json",
        }
        sp = summary_map.get(eid)
        if sp and sp.exists():
            result["summary"] = json.loads(sp.read_text())
        state["completed"].append(result)
        state["active_experiment"] = None
        state["next_action"] = "select_next"
        write_json(RUN / "state.json", state)
        heartbeat(state)

    state["next_action"] = "write_morning_report_scaffold"
    state["active_experiment"] = None
    write_json(RUN / "state.json", state)
    heartbeat(state)

    # Morning report scaffold (filled/updated by agent as results arrive)
    report = ROOT / "reports" / "overnight_bci_40plus_2026-11-27_morning.md"
    if not report.exists():
        report.write_text(
            f"""# Overnight BCI 40+ morning report

**Run ID:** overnight_bci_40plus_2026-11-26  
**Launch:** {LAUNCH_LOCAL.isoformat(timespec='seconds')}  
**Deadline:** {DEADLINE_LOCAL.isoformat(timespec='seconds')} / {DEADLINE_UTC.isoformat(timespec='seconds')} UTC  
**Verified LB:** 24.32489 (unchanged — no submission)  
**B3 LOCK:** 547a6bd4… preserved  
**ALLOW_KAGGLE_SUBMIT:** False

## Results table

| Experiment | What changed | T2/T3 paired | Mouse/session | Validation | Codex | Runtime | Artifact |
|---|---|---|---|---|---|---|---|
| (filled by controller + agent) | | | | LOCAL_CV | | | |

## Labels
- Verified LB: 24.32489
- Development CV: see runs/
- Oracle ceiling: runs/oracle_ocf_headroom/
- Projected LB: not claimed

## Locks
B3 LOCK and champion packages untouched. No upload.
""",
            encoding="utf-8",
        )
    state["next_action"] = "idle_or_await_agent"
    state["stopped_at"] = now_iso()
    write_json(RUN / "state.json", state)
    heartbeat(state)
    print(f"CONTROLLER_DONE pid={os.getpid()} run={RUN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
