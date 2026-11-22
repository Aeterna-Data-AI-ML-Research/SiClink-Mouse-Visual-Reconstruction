#!/usr/bin/env python3
"""Run stranded Rung-2 winners through Rung-3 with 2700s timeout (salvage wave).

Does NOT kill the live daemon. Prefer: touch STOP after current worker exits,
then run this, then restart daemon — OR inject via SALVAGE_QUEUE.json which
the patched daemon drains first each cycle.

ALLOW_KAGGLE_SUBMIT=False forever.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.autoresearch.salvage_queue import write_salvage_manifest  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, ensure_volume_tmpdir  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

PY = os.environ.get("SICLINK_PYTHON", sys.executable)
WORKER = ROOT / "scripts" / "autoresearch_worker.py"
AR = ROOT / "runs" / "autoresearch"


def main() -> int:
    ensure_volume_tmpdir()
    assert ALLOW_KAGGLE_SUBMIT is False
    # refuse if a worker is mid-flight
    import subprocess as sp

    ps = sp.run(["pgrep", "-fl", "autoresearch_worker.py"], capture_output=True, text=True)
    if ps.stdout.strip():
        print("REFUSE: worker in flight — wait for clean exit:\n", ps.stdout)
        return 3

    man = write_salvage_manifest()
    blob = json.loads(man.read_text())
    print(f"salvage jobs: {blob['n']} → {man}")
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

    for job in blob["daemon_queue"]:
        hyp, cfg = job["hyp"], job["cfg"]
        timeout = int(job.get("timeout", 2700))
        print(f"=== SALVAGE {hyp} {cfg} timeout={timeout} ===", flush=True)
        cmd = [PY, "-u", str(WORKER), "--hyp", hyp, "--cfg", json.dumps(cfg), "--epochs", "8"]
        try:
            p = subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=timeout)
            print(f"rc={p.returncode} hyp={hyp}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"TIMEOUT hyp={hyp}", flush=True)
        time.sleep(2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
