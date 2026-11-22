#!/usr/bin/env python3
"""Idempotent applicator note — actual patches live in-repo via direct file edits.

This script only validates that no autoresearch_worker is running and then
prints the checklist. Edits are applied by the agent between cycles.
"""
from __future__ import annotations

import subprocess
import sys


def main() -> int:
    ps = subprocess.run(["pgrep", "-fl", "autoresearch_worker.py"], capture_output=True, text=True)
    if ps.stdout.strip():
        print("BLOCKED — worker in flight:\n", ps.stdout)
        return 3
    print("CLEAR — safe to patch worker/gates/daemon/closed_set_cv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
