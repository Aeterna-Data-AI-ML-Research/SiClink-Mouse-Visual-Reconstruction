"""Live heartbeat for the non-stop autoresearch daemon."""
from __future__ import annotations

import json
import time
from pathlib import Path

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()
AR = ROOT / "runs" / "autoresearch"
HB = AR / "HEARTBEAT.json"


def beat(**kwargs) -> None:
    AR.mkdir(parents=True, exist_ok=True)
    prev = {}
    if HB.exists():
        try:
            prev = json.loads(HB.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    prev.update(kwargs)
    prev["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
    prev["ts_unix"] = time.time()
    prev["allow_kaggle_submit"] = False
    HB.write_text(json.dumps(prev, indent=2, default=str), encoding="utf-8")
