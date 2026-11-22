#!/usr/bin/env python3
"""Non-stop SiClink autoresearch daemon (Cycle 2 → ∞).

Stops ONLY when ``runs/autoresearch/STOP`` exists.
Each hypothesis runs in an isolated subprocess (timeout) so MPS hangs cannot kill the loop.
ALLOW_KAGGLE_SUBMIT=False forever. Zero uploads. Zero sources/** edits.
"""
from __future__ import annotations

import json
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

from siclink.autoresearch.champion import AR, ensure_dirs, seed_champion_latest_from_anchor  # noqa: E402
from siclink.autoresearch.heartbeat import beat  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, ensure_volume_tmpdir  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

PY = os.environ.get("SICLINK_PYTHON", sys.executable)
STOP = AR / "STOP"
PIDF = AR / "daemon.pid"
LOG = AR / "daemon_py.log"
WORKER = ROOT / "scripts" / "autoresearch_worker.py"

# Rung-3 needs full-bank refit + 30k PNG pack on slow volume → 2700s safety net
RUNG3_TIMEOUT = 2700
CV_TIMEOUT = 1500

# Priority wave then infinite mutator configs
QUEUE: list[dict] = [
    # H2 S3 specialists — alpha grid (leak fixed; re-validate)
    {"hyp": "H2_S3_InSession_Shrinkage", "cfg": {"session_alpha": 0.25, "tau": 0.75, "beta": 0.0, "only_tasks": ["S3"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    {"hyp": "H2_S3_InSession_Shrinkage", "cfg": {"session_alpha": 0.35, "tau": 1.0, "beta": 0.0, "only_tasks": ["S3"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    {"hyp": "H2_S3_InSession_Shrinkage", "cfg": {"session_alpha": 0.5, "tau": 0.5, "beta": 0.25, "only_tasks": ["S3"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    # H3 CSLS across tasks
    {"hyp": "H3_CSLS_Hubness_Debias", "cfg": {"beta": 0.25, "tau": 0.75, "only_tasks": ["S1", "S2", "S3"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    {"hyp": "H3_CSLS_Hubness_Debias", "cfg": {"beta": 0.5, "tau": 1.0, "only_tasks": ["S2", "S3"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    {"hyp": "H3_CSLS_Hubness_Debias", "cfg": {"beta": 0.75, "tau": 0.75, "only_tasks": ["S3"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    # H4 noise whiten
    {"hyp": "H4_Residual_dPCA_NoiseWhiten", "cfg": {"noise_pcs": 2, "beta": 0.25, "tau": 0.75, "only_tasks": ["S2", "S3"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    {"hyp": "H4_Residual_dPCA_NoiseWhiten", "cfg": {"noise_pcs": 4, "beta": 0.25, "tau": 1.0, "only_tasks": ["S3"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    {"hyp": "H4_Residual_dPCA_NoiseWhiten", "cfg": {"noise_pcs": 8, "session_alpha": 0.35, "beta": 0.25, "tau": 0.75, "only_tasks": ["S3"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    # H5 S2 specialist (huber + CSLS)
    {"hyp": "H5_S2_RepeatSNR_MultiWindow", "cfg": {"huber": True, "beta": 0.35, "tau": 0.5, "only_tasks": ["S2"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    {"hyp": "H5_S2_RepeatSNR_MultiWindow", "cfg": {"huber": True, "beta": 0.5, "tau": 0.75, "only_tasks": ["S2"], "top_m": 32}, "timeout": RUNG3_TIMEOUT},
    # v2 high-ceiling levers (behind salvage)
    {"hyp": "H6_v2_STA_Whitened_ForwardV1", "cfg": {"v2": True, "beta": 0.25, "tau": 0.75, "top_m": 48, "only_tasks": ["S1", "S2", "S3"]}, "timeout": RUNG3_TIMEOUT},
    {"hyp": "H7_MultiScale_TCN_Contrastive", "cfg": {"beta": 0.35, "tau": 1.0, "top_m": 32, "only_tasks": ["S2", "S3"]}, "timeout": RUNG3_TIMEOUT},
    {"hyp": "H8_v2_OpenSet_S1", "cfg": {"v2": True, "beta": 0.25, "tau": 0.75, "top_m": 32, "only_tasks": ["S1"]}, "timeout": RUNG3_TIMEOUT},
]


def log(msg: str) -> None:
    AR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def mutator_configs(cycle: int) -> list[dict]:
    """H9 infinite mutator — non-duplicate grids from cycle index."""
    alphas = [0.2, 0.3, 0.4, 0.55, 0.7]
    betas = [0.0, 0.2, 0.4, 0.6]
    taus = [0.5, 0.75, 1.0, 1.25]
    pcs = [0, 1, 2, 4]
    a = alphas[cycle % len(alphas)]
    b = betas[(cycle // 2) % len(betas)]
    t = taus[(cycle // 3) % len(taus)]
    k = pcs[(cycle // 5) % len(pcs)]
    task = ["S3", "S2", "S1", "S3"][cycle % 4]
    return [
        {
            "hyp": "H9_Infinite_Mutator_And_Simplex_Ensembler",
            "cfg": {
                "session_alpha": a,
                "beta": b,
                "tau": t,
                "noise_pcs": k,
                "top_m": 32 if cycle % 2 == 0 else 48,
                "huber": True,
                "only_tasks": [task],
                "use_ensemble_cache": True,
            },
            "timeout": RUNG3_TIMEOUT,
        }
    ]


def drain_salvage_jobs() -> list[dict]:
    """Prefer stranded Rung-2 winners before the normal queue."""
    man = AR / "SALVAGE_QUEUE.json"
    if not man.exists():
        try:
            from siclink.autoresearch.salvage_queue import write_salvage_manifest

            write_salvage_manifest(man)
        except Exception as e:
            log(f"salvage manifest skip: {e}")
            return []
    try:
        blob = json.loads(man.read_text(encoding="utf-8"))
    except Exception:
        return []
    jobs = blob.get("daemon_queue") or []
    # consume once
    man.rename(man.with_suffix(".json.drained"))
    log(f"salvage drain n={len(jobs)}")
    return jobs


def already_running() -> bool:
    if not PIDF.exists():
        return False
    try:
        old = int(PIDF.read_text().strip())
    except Exception:
        return False
    try:
        os.kill(old, 0)
        return old != os.getpid()
    except OSError:
        return False


def run_worker(job: dict) -> int:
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
    cmd = [
        PY,
        "-u",
        str(WORKER),
        "--hyp",
        job["hyp"],
        "--cfg",
        json.dumps(job["cfg"]),
        "--epochs",
        str(job.get("epochs", 8)),
    ]
    log(f"spawn {job['hyp']} cfg={job['cfg']} timeout={job['timeout']}")
    beat(phase="spawn", hyp=job["hyp"], cfg=job["cfg"])
    try:
        p = subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=int(job["timeout"]))
        log(f"worker rc={p.returncode} hyp={job['hyp']}")
        return p.returncode
    except subprocess.TimeoutExpired:
        log(f"TIMEOUT hyp={job['hyp']}")
        beat(phase="timeout", hyp=job["hyp"])
        return -9


def main() -> int:
    ensure_volume_tmpdir()
    ensure_dirs()
    assert ALLOW_KAGGLE_SUBMIT is False

    if already_running():
        log(f"another daemon alive (pid file {PIDF}); exiting")
        return 0

    PIDF.write_text(str(os.getpid()), encoding="utf-8")
    log(f"=== NON-STOP AUTORESEARCH DAEMON pid={os.getpid()} ===")
    beat(phase="boot", pid=os.getpid(), status="running")

    from siclink.paths import load_paths
    from pathlib import Path as P

    champ = P(ROOT) / "submissions" / "champion_latest" / "kaggle_submission.zip"
    if not champ.exists():
        seed_champion_latest_from_anchor()
        log("seeded champion_latest from exp05")

    cycle = 0
    seen = set()
    salvage_once = True
    try:
        while not STOP.exists():
            cycle += 1
            beat(phase="cycle", cycle=cycle, status="running")
            # primary wave then mutator forever
            jobs = list(QUEUE) if cycle == 1 else []
            # every cycle also append mutator job(s)
            jobs.extend(mutator_configs(cycle))
            # on cycle 1 run full QUEUE once; subsequent cycles only mutators + rotate QUEUE item
            if cycle > 1:
                jobs = [QUEUE[(cycle - 2) % len(QUEUE)]] + mutator_configs(cycle)
            # Salvage stranded Rung-2 winners FIRST (once per daemon boot)
            if salvage_once:
                salv = drain_salvage_jobs()
                if salv:
                    jobs = salv + jobs
                salvage_once = False

            for job in jobs:
                if STOP.exists():
                    break
                key = job["hyp"] + json.dumps(job["cfg"], sort_keys=True)
                # allow re-run after full pass; skip exact dup within same cycle only
                if key in seen and cycle == 1:
                    continue
                seen.add(key)
                beat(heartbeat=True, cycle=cycle, hyp=job["hyp"], queue_left=len(jobs))
                rc = run_worker(job)
                beat(last_rc=rc, last_hyp=job["hyp"], cycle=cycle)
                # brief pause for disk flush
                time.sleep(2)

            log(f"cycle {cycle} complete; looping (STOP not present)")
            # write heartbeat even between cycles
            for _ in range(6):
                if STOP.exists():
                    break
                beat(phase="between_cycles", cycle=cycle)
                time.sleep(10)
    finally:
        beat(phase="shutdown", status="stopped")
        if PIDF.exists() and PIDF.read_text().strip() == str(os.getpid()):
            PIDF.unlink(missing_ok=True)
        log("daemon exit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
