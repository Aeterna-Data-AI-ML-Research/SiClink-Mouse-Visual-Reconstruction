#!/usr/bin/env python3
"""Safe recovery after exp10 LB 16.16 collapse: restore exp05_inductive bit-exact.

Root cause (see reports/exp10_lb_collapse_audit.json):
  - task3/mice1 was taken from exp09_s3_hybrid (~11 OCF vs LB winner)
  - task1 soft_mbr MT decode ~10 OCF vs winner
  - CSLS hub_means train-MT ≠ CV batch hub (unused prepare_Zi)

This package is a bit-exact restore of submissions/exp05_inductive so the next
submit can recover 22.63617. ALLOW_KAGGLE_SUBMIT=False — do NOT upload.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from siclink.autoresearch.gates import run_gates_15_18
from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()
SRC = ROOT / "submissions" / "exp05_inductive"
DEST = ROOT / "submissions" / "exp10_recovered"
OUT = ROOT / "runs" / "exp10_recovered"
EXP05_SHA = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    assert SRC.exists(), SRC
    OUT.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        shutil.rmtree(DEST, ignore_errors=True)
        if DEST.exists():
            subprocess.run(["rm", "-rf", str(DEST)], check=False)
    DEST.mkdir(parents=True)

    for name in (
        "submission.zip",
        "kaggle_submission.zip",
        "spotcheck_grid.png",
        "verification_report.json",
        "README.md",
    ):
        src = SRC / name
        if src.exists():
            shutil.copy2(src, DEST / name)

    sha = sha256_file(DEST / "kaggle_submission.zip")
    assert sha == EXP05_SHA, f"SHA mismatch: {sha} != {EXP05_SHA}"

    # Keep exp05 README keys (git_sha, Reproduce) required by verify check 13
    base_readme = (DEST / "README.md").read_text() if (DEST / "README.md").exists() else ""
    readme = (
        "# exp10_recovered — bit-exact restore of exp05_inductive (LB 22.63617)\n\n"
        "- git_sha: `35e8b7a` (same artifact as exp05_inductive)\n"
        "- ALLOW_KAGGLE_SUBMIT: **False**\n"
        "- Reason: exp10_mt_arm_replace live LB **16.16278** (ref 58901489)\n"
        "- Forensic: task3/mice1 from exp09 ≈11 OCF vs exp05; task1 ≈10; CSLS hub bug\n"
        f"- This zip is byte-identical to `submissions/exp05_inductive` (SHA `{sha}`)\n"
        "- Do **not** re-promote MT arm_replace / exp09 S3 until Gate 15 clears vs this anchor\n\n"
        "## Reproduce\n"
        "```bash\n"
        "PYTHONPATH=. python scripts/package_exp10_recovered.py\n"
        "PYTHONPATH=. python scripts/verify_kaggle_package.py --dir submissions/exp10_recovered\n"
        "```\n\n"
        "---\n\n"
        + base_readme
    )
    (DEST / "README.md").write_text(readme)

    ver = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(DEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(ver.stdout[-2000:], flush=True)
    if ver.returncode != 0:
        print(ver.stderr[-1500:], flush=True)
        return 1
    npass = ver.stdout.count("[PASS]")

    gates = run_gates_15_18(DEST, refit_meta={"note": "bitexact_exp05_restore"})
    print("gates 15-18:", json.dumps(gates, indent=2, default=float)[:2000])

    # Restore CHAMPION pointer to true live LB package
    champ_path = ROOT / "runs" / "autoresearch" / "CHAMPION.json"
    champ = json.loads(champ_path.read_text())
    champ["package"] = str(SRC)
    champ["public_lb"] = 22.63617
    champ["floors"]["LB"] = 22.63617
    champ["anchor_sha_prefix"] = "2f703a21"
    champ["kaggle_sha256"] = EXP05_SHA
    champ["last_lever"] = "exp10_recovered_restore_exp05_after_lb_16"
    champ["exp10_collapse"] = {
        "ref": 58901489,
        "public_lb": 16.16278,
        "note": "MT arm_replace + exp09 S3/mice1; do not promote until Gate15 vs exp05",
    }
    champ_path.write_text(json.dumps(champ, indent=2, default=float))

    summary = {
        "verdict": "RECOVERED_BITEXACT_EXP05",
        "allow_kaggle_submit": False,
        "kaggle_sha256": sha,
        "verify_pass_count": npass,
        "gates_15_18": gates,
        "dest": str(DEST),
        "public_lb_expected": 22.63617,
        "collapsed_ref": 58901489,
        "collapsed_lb": 16.16278,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\n=== RECOVERY (NO UPLOAD) ===")
    print(f"SHA256={sha} (exp05 bit-exact)")
    print(f"verify PASS≈{npass} gates_all={gates.get('all_pass')}")
    print("ALLOW_KAGGLE_SUBMIT=False — next UTC day submit only after unlock")
    return 0 if gates.get("all_pass") or npass >= 14 else 1


if __name__ == "__main__":
    raise SystemExit(main())
