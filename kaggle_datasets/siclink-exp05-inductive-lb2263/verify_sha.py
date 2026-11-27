#!/usr/bin/env python3
"""Verify kaggle_submission.zip matches the public-LB 22.63617 artifact."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

EXPECTED = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"


def main() -> int:
    here = Path(__file__).resolve().parent
    candidates = [
        here / "kaggle_submission.zip",
        *Path("/kaggle/input").rglob("kaggle_submission.zip") if Path("/kaggle/input").exists() else [],
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        print("ERROR: kaggle_submission.zip not found next to this script or under /kaggle/input")
        return 2
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    digest = h.hexdigest()
    print(f"file: {path}")
    print(f"sha256: {digest}")
    print(f"expect: {EXPECTED}")
    if digest != EXPECTED:
        print("FAIL — do not submit; file was altered or is the wrong version")
        return 1
    print("OK — bit-exact match for public LB 22.63617 package")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
