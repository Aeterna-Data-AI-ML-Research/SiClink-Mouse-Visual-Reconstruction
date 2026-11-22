"""Shared constants/helpers for exp06_overnight stages (no MPS + fork in same process)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, TMP_CACHE_ROOT, ensure_volume_tmpdir  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp06_overnight"
SUB = ROOT / "submissions" / "exp06_inductive"
CACHE = ROOT / ".cache_tmp" / "exp06_overnight"
STATE = OUT / "state.json"
LOG = OUT / "overnight.log"

FLOORS = {
    "S1": 19.92522,
    "S2": 23.66594,
    "S3": 17.91860,
    "equal_mean": 20.50325,
    "fold0": {"S1": 19.86678, "S2": 26.79808, "S3": 18.03601},
    "fold1": {"S1": 19.98366, "S2": 20.53380, "S3": 17.80119},
}
PROMOTE_DELTA = 0.15
FOLD_REGRESS_MAX = 0.25  # may not go below exp03_fold - 0.25
LB_BRIDGE = 2.13292  # 2-fold EM → LB
ANCHOR_KAGGLE = ROOT / "submissions" / "exp05_inductive" / "kaggle_submission.zip"
ANCHOR_PNG = ROOT / "submissions" / "exp05_inductive" / "submission.zip"
ANCHOR_SHA_PREFIX = "2f703a21"


def setup() -> None:
    ensure_volume_tmpdir()
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    assert ALLOW_KAGGLE_SUBMIT is False


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def update_state(**kwargs) -> dict:
    st = load_json(STATE, {}) or {}
    st.update(kwargs)
    st["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    dump_json(STATE, st)
    return st


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def equal_mean(s1, s2, s3) -> float:
    return float((s1 + s2 + s3) / 3.0)


def promotes(task_key: str, fold0: float, fold1: float) -> tuple[bool, str]:
    """2-fold mean >= floor+0.15 AND each fold >= exp03_fold - 0.25."""
    floor = FLOORS[task_key]
    f0 = FLOORS["fold0"][task_key]
    f1 = FLOORS["fold1"][task_key]
    mean = 0.5 * (fold0 + fold1)
    if mean < floor + PROMOTE_DELTA:
        return False, f"2fold {mean:.5f} < floor+Δ {floor + PROMOTE_DELTA:.5f}"
    if fold0 < f0 - FOLD_REGRESS_MAX:
        return False, f"fold0 {fold0:.5f} < exp03_f0-0.25 {f0 - FOLD_REGRESS_MAX:.5f}"
    if fold1 < f1 - FOLD_REGRESS_MAX:
        return False, f"fold1 {fold1:.5f} < exp03_f1-0.25 {f1 - FOLD_REGRESS_MAX:.5f}"
    return True, "ok"
