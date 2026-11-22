"""CHAMPION.json + ledger helpers for the 6-slot (task × mouse) Pareto ratchet."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()
AR = ROOT / "runs" / "autoresearch"
CHAMPION_PATH = AR / "CHAMPION.json"
LEDGER = AR / "EXPERIMENT_LEDGER.jsonl"
SCORE_INC = AR / "SCORE_INCREASES.md"
CHAMP_SUB = ROOT / "submissions" / "champion_latest"
MILESTONES = ROOT / "submissions" / "milestones"
ANCHOR = ROOT / "submissions" / "exp05_inductive"

FLOORS = {
    "S1": 19.92522,
    "S2": 23.66594,
    "S3": 17.91860,
    "equal_mean": 20.50325,
    "LB": 22.63617,
    "sha_prefix": "2f703a21",
    "fold0": {"S1": 19.86678, "S2": 26.79808, "S3": 18.03601},
    "fold1": {"S1": 19.98366, "S2": 20.53380, "S3": 17.80119},
}
TASKS = ("S1", "S2", "S3")
MICE = ("mice1", "mice2")
LB_BRIDGE = 2.13292


def ensure_dirs() -> None:
    AR.mkdir(parents=True, exist_ok=True)
    (AR / "ensembles").mkdir(parents=True, exist_ok=True)
    CHAMP_SUB.mkdir(parents=True, exist_ok=True)
    MILESTONES.mkdir(parents=True, exist_ok=True)


def default_champion() -> dict:
    slots = {}
    for t in TASKS:
        for m in MICE:
            slots[f"{t}/{m}"] = {
                "source": "exp05_bitexact_exp03",
                "ocf_2fold": FLOORS[t],  # task-level floor proxy until per-mouse known
                "fold0": None,
                "fold1": None,
                "sha256_slice": None,
                "lever": "baseline",
            }
    return {
        "initialized": time.strftime("%Y-%m-%d %H:%M:%S"),
        "package": str(CHAMP_SUB),
        "anchor_sha_prefix": FLOORS["sha_prefix"],
        "public_lb": FLOORS["LB"],
        "floors": FLOORS,
        "slots": slots,
        "task_winners": {"S1": "exp03_floor", "S2": "exp03_floor", "S3": "exp03_floor"},
        "equal_mean_2fold": FLOORS["equal_mean"],
        "est_lb": FLOORS["LB"],
        "milestone": 0,
    }


def load_champion() -> dict:
    ensure_dirs()
    if not CHAMPION_PATH.exists():
        c = default_champion()
        save_champion(c)
        return c
    return json.loads(CHAMPION_PATH.read_text(encoding="utf-8"))


def save_champion(c: dict) -> None:
    ensure_dirs()
    CHAMPION_PATH.write_text(json.dumps(c, indent=2, default=str), encoding="utf-8")


def seed_champion_latest_from_anchor() -> str:
    """Bit-exact copy exp05 → champion_latest. Returns kaggle SHA256."""
    import hashlib

    ensure_dirs()
    for name in ("submission.zip", "kaggle_submission.zip", "spotcheck_grid.png", "README.md"):
        src = ANCHOR / name
        if src.exists():
            shutil.copy2(src, CHAMP_SUB / name)
    # write champion README
    (CHAMP_SUB / "README.md").write_text(
        f"""# champion_latest

- Seeded bit-exact from `submissions/exp05_inductive` (LB {FLOORS['LB']})
- git-safe: ALLOW_KAGGLE_SUBMIT=False
- Autoresearch updates splice promoted (task, mouse) slices only

## Reproduce

```bash
python scripts/run_autoresearch_cycle.py --once
python scripts/verify_kaggle_package.py --dir submissions/champion_latest
```
""",
        encoding="utf-8",
    )
    h = hashlib.sha256()
    with (CHAMP_SUB / "kaggle_submission.zip").open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def append_ledger(row: dict) -> None:
    ensure_dirs()
    row = {**row, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def append_score_increase(line: str) -> None:
    ensure_dirs()
    if not SCORE_INC.exists():
        SCORE_INC.write_text(
            "# SCORE_INCREASES — Autoresearch milestones\n\n"
            "Format: `[IST] 🏆 MILESTONE #N | Slot…`\n\n",
            encoding="utf-8",
        )
    with SCORE_INC.open("a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")
