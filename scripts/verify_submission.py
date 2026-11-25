#!/usr/bin/env python3
"""Mandatory pre-upload checklist: 14/14 format + Gate 15 + Gate 16.

Gate 15 vs live LB anchor submissions/exp05_inductive (SHA 2f703a21…) is
**permanently required** before any Kaggle upload.

ALLOW_KAGGLE_SUBMIT=False — this script never uploads.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    args = ap.parse_args()
    d = args.dir if args.dir.is_absolute() else ROOT / args.dir

    print("=== 14/14 format verify ===")
    r14 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(d)],
        cwd=ROOT,
    )
    if r14.returncode != 0:
        print("FAIL: format verify")
        return 1

    print("\n=== Gate 15 + Gate 16 (mandatory vs exp05 2f703a21…) ===")
    r15 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_gate15_anchor.py"), "--dir", str(d)],
        cwd=ROOT,
    )
    if r15.returncode != 0:
        print("FAIL: Gate 15/16 — do NOT upload; FALLBACK_TO_EXP10_RECOVERED")
        return 1

    print("\nALL GATES PASS — still ALLOW_KAGGLE_SUBMIT=False until user unlock + next UTC day")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
