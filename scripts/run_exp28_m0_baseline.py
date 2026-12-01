#!/usr/bin/env python3
"""Milestone 0: bank verified ~35.72 KRR+Hungarian floor (TRANSDUCTIVE).

Steps: sanity → full predict → PNG/kaggle package → 14/14 verify → CV harness.
ALLOW_KAGGLE_SUBMIT must remain False (no submit).
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from siclink.exp28_krr_assign.baseline import BaselineConfig, predict_all
from siclink.exp28_krr_assign.cv_harness import compute_S_OCF_340, run_cv_harness
from siclink.exp28_krr_assign.sanity import run_sanity
from siclink.paths import ALLOW_KAGGLE_SUBMIT, TMP_CACHE_ROOT

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp28_krr_assign"
SUB = ROOT / "submissions" / "exp28_krr_baseline_35p72"
COUNTS = {"task1": 2720, "task2": 5496, "task3": 21984}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "m0_run.log").open("a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] {msg}\n")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_packages(pred: dict[str, np.ndarray]) -> dict:
    import numpy as np

    SUB.mkdir(parents=True, exist_ok=True)
    png_zip = SUB / "submission.zip"
    # PNG zip
    with zipfile.ZipFile(png_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for task, n in COUNTS.items():
            for i in range(n):
                sid = f"test_{task}_pic{i}"
                arr = (np.asarray(pred[sid]) * 255).astype(np.uint8)
                assert arr.shape == (64, 64)
                buf = io.BytesIO()
                Image.fromarray(arr, mode="L").save(buf, format="PNG")
                zf.writestr(f"{task}/{sid}.png", buf.getvalue())
    # Canonical adapter: PNG zip → kaggle_submission.zip
    import subprocess

    kaggle_zip = SUB / "kaggle_submission.zip"
    if kaggle_zip.exists():
        kaggle_zip.unlink()
    subprocess.check_call(
        [
            sys.executable,
            str(ROOT / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"),
            str(png_zip),
            str(kaggle_zip),
        ],
        cwd=str(ROOT),
    )
    import subprocess as _sp

    git_sha = _sp.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    readme = SUB / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# exp28_krr_baseline_35p72",
                "",
                "- tag: **TRANSDUCTIVE** (`docs/compliance.md`) — block Hungarian + Task-1 cross-session refinement",
                f"- git_sha: `{git_sha}`",
                "- ALLOW_KAGGLE_SUBMIT: **False**",
                "- Source: `mufasasimon/siclink-identify-don-t-generate-lb-35-717` (Public LB **35.71766**)",
                "- External assets: Noto Sans CJK SC Regular (SIL OFL); table-of-general-standard-chinese-characters (MIT)",
                f"- kaggle SHA256: `{sha256_file(kaggle_zip)}`",
                "",
                "## Reproduce",
                "",
                "```bash",
                "COPYFILE_DISABLE=1 MPLBACKEND=Agg PYTHONPATH=. \\",
                "  python -u scripts/run_exp28_m0_baseline.py --skip-cv",
                "python scripts/verify_kaggle_package.py --dir submissions/exp28_krr_baseline_35p72",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {
        "png_zip": str(png_zip),
        "kaggle_zip": str(kaggle_zip),
        "png_sha256": sha256_file(png_zip),
        "kaggle_sha256": sha256_file(kaggle_zip),
        "git_sha": git_sha,
        "adapter": "sources/kaggle_submission_adapter/convert_to_kaggle.py",
    }


def verify_14() -> dict:
    import subprocess

    cmd = [sys.executable, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(SUB)]
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    log(p.stdout[-2000:] if p.stdout else "")
    if p.stderr:
        log("verify stderr: " + p.stderr[-1000:])
    # Parse pass_count from printed lines
    passes = sum(1 for line in (p.stdout or "").splitlines() if line.startswith("[PASS]"))
    fails = sum(1 for line in (p.stdout or "").splitlines() if line.startswith("[FAIL]"))
    return {"returncode": p.returncode, "pass_count": passes, "fail_count": fails, "ok_14": passes == 14 and fails == 0}


def main():
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--skip-predict", action="store_true")
    ap.add_argument("--skip-sanity", action="store_true")
    ap.add_argument("--skip-socf", action="store_true")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "EXPERIMENT_LEDGER.jsonl").touch()
    log(f"TMP_CACHE_ROOT={TMP_CACHE_ROOT}")
    log("compliance_tag=TRANSDUCTIVE")

    summary: dict = {"milestone": 0, "compliance_tag": "TRANSDUCTIVE", "allow_kaggle_submit": False}

    if not args.skip_predict:
        log("=== PREDICT ALL ===")
        t0 = time.time()
        pred, meta = predict_all(cfg=BaselineConfig(), log=log)
        summary["predict_meta"] = meta
        summary["predict_seconds"] = time.time() - t0
        assert len(pred) == 30200
        log("=== PACKAGE ===")
        summary["package"] = write_packages(pred)
        log(f"kaggle_sha256={summary['package']['kaggle_sha256']}")
        log("=== VERIFY 14/14 ===")
        summary["verify"] = verify_14()
        log(f"verify={summary['verify']}")

    if not args.skip_sanity:
        log("=== SANITY ===")
        summary["sanity"] = run_sanity(OUT)
        log(
            f"sanity cand_beats_random m1={summary['sanity']['ll_mice1_s1']['cand_beats_random']} "
            f"m2={summary['sanity']['ll_mice2_s1']['cand_beats_random']}"
        )

    if not args.skip_socf:
        log("=== S_OCF_340 ===")
        S340 = compute_S_OCF_340()
        summary["S_OCF_340_diag_mean"] = float(np.diag(S340).mean())

    if not args.skip_cv:
        log("=== CV HARNESS ===")
        summary["cv"] = run_cv_harness(OUT)

    (OUT / "M0_SUMMARY.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    log("wrote M0_SUMMARY.json")
    # Milestone gate print
    print("\n===== MILESTONE 0 SUMMARY =====")
    print(json.dumps({
        "compliance_tag": "TRANSDUCTIVE",
        "verify_14": summary.get("verify"),
        "kaggle_sha256": (summary.get("package") or {}).get("kaggle_sha256"),
        "equal_mean_ocf_cv": (summary.get("cv") or {}).get("equal_mean_ocf"),
        "OCF_T1": (summary.get("cv") or {}).get("OCF_T1"),
        "OCF_T2": (summary.get("cv") or {}).get("OCF_T2"),
        "OCF_T3": (summary.get("cv") or {}).get("OCF_T3"),
        "S_OCF_340_diag_mean": summary.get("S_OCF_340_diag_mean"),
        "sanity_m1_beats": (summary.get("sanity") or {}).get("ll_mice1_s1", {}).get("cand_beats_random"),
    }, indent=2))


if __name__ == "__main__":
    main()
