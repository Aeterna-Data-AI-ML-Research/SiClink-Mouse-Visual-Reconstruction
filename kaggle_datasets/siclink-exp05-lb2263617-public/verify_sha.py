#!/usr/bin/env python3
"""Verify the scored SiClink package (CSV payload SHA is authoritative)."""
from __future__ import annotations

import hashlib
import sys
import zipfile
from pathlib import Path

EXPECTED_CSV = "d3b4502b935a32f433637a816e6d9030b1b968a29a1ae87d1845c310bef71270"
# Original uploaded archive (Kaggle may auto-extract this to kaggle_submission/submission.csv)
EXPECTED_ZIP = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    root = Path(__file__).resolve().parent
    csv_path = root / "kaggle_submission" / "submission.csv"
    zip_path = root / "kaggle_submission.zip"

    if csv_path.is_file():
        digest = sha256(csv_path.read_bytes())
        print(f"submission.csv sha256: {digest}")
        if digest != EXPECTED_CSV:
            print("FAIL: CSV SHA mismatch", file=sys.stderr)
            return 1
        print(f"OK {EXPECTED_CSV}")
        return 0

    if zip_path.is_file():
        zdig = sha256(zip_path.read_bytes())
        print(f"kaggle_submission.zip sha256: {zdig}")
        with zipfile.ZipFile(zip_path, "r") as zf:
            cdig = sha256(zf.read("submission.csv"))
        print(f"submission.csv sha256: {cdig}")
        if cdig != EXPECTED_CSV:
            print("FAIL: CSV SHA mismatch", file=sys.stderr)
            return 1
        print(f"OK csv={EXPECTED_CSV}")
        if zdig == EXPECTED_ZIP:
            print(f"OK zip={EXPECTED_ZIP}")
        else:
            print(f"NOTE: zip bytes differ from original archive (still OK if CSV matches).")
        return 0

    print("FAIL: neither kaggle_submission/submission.csv nor kaggle_submission.zip found", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
