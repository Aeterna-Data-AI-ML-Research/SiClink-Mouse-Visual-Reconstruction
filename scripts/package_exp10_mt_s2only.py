#!/usr/bin/env python3
"""exp10_mt_s2only: bit-exact exp05 task1+task3 + exp10_mt_v2 task2.

ALLOW_KAGGLE_SUBMIT=False — splice only, do NOT upload.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

DEST = ROOT / "submissions" / "exp10_mt_s2only"
OUT = ROOT / "runs" / "exp10_mt_s2only"
ANCHOR = ROOT / "submissions" / "exp05_inductive"
ANCHOR_PNG = ANCHOR / "submission.zip"
ANCHOR_KAG = ANCHOR / "kaggle_submission.zip"
MT_V2_PNG = ROOT / "submissions" / "exp10_mt_v2" / "submission.zip"
EXP05_SHA = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"
EXPECTED = {"task1": 2720, "task2": 5496, "task3": 21984}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    assert ANCHOR_PNG.exists() and MT_V2_PNG.exists()
    sha_anchor = sha256_file(ANCHOR_KAG)
    assert sha_anchor == EXP05_SHA, sha_anchor
    assert sha_anchor.startswith("2f703a21")

    if DEST.exists():
        shutil.rmtree(DEST, ignore_errors=True)
        if DEST.exists():
            subprocess.run(["rm", "-rf", str(DEST)], check=False)
    DEST.mkdir(parents=True)

    tmp = Path("/tmp/exp10_mt_s2only_pack")
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tmp_png = tmp / "submission.zip"

    counts = {"task1": 0, "task2": 0, "task3": 0}
    print("[s2only] splicing zips in-RAM…", flush=True)
    with zipfile.ZipFile(tmp_png, "w", compression=zipfile.ZIP_STORED) as zout:
        with zipfile.ZipFile(ANCHOR_PNG) as z05, zipfile.ZipFile(MT_V2_PNG) as zv2:
            # task1 + task3 from exp05
            for name in z05.namelist():
                if "/._" in name or Path(name).name.startswith("._"):
                    continue
                if not name.endswith(".png"):
                    continue
                task = name.split("/", 1)[0]
                if task not in ("task1", "task3"):
                    continue
                zout.writestr(name, z05.read(name))
                counts[task] += 1
            # task2 from exp10_mt_v2
            for name in zv2.namelist():
                if "/._" in name or Path(name).name.startswith("._"):
                    continue
                if not name.endswith(".png"):
                    continue
                if not name.startswith("task2/"):
                    continue
                zout.writestr(name, zv2.read(name))
                counts["task2"] += 1

    for task, n in EXPECTED.items():
        assert counts[task] == n, (task, counts[task], n)
    print(f"[s2only] counts={counts}", flush=True)

    adapter = ROOT / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("c2k", adapter)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    tmp_kag = tmp / "kaggle_submission.partial.zip"
    mod.convert(tmp_png, tmp_kag)
    shutil.copy2(tmp_png, DEST / "submission.zip")
    shutil.copy2(tmp_kag, DEST / "kaggle_submission.zip")
    sha = sha256_file(DEST / "kaggle_submission.zip")
    assert sha != EXP05_SHA, "must differ from exp05 (task2 replaced)"
    assert sha.startswith("2f703a21") is False

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        pass

    (DEST / "README.md").write_text(
        f"""# exp10_mt_s2only — exp05 task1+task3 + exp10_mt_v2 task2

- git_sha: `{git_sha}`
- ALLOW_KAGGLE_SUBMIT: **False**
- task1/task3: bit-exact from `submissions/exp05_inductive` (`2f703a21…`)
- task2: bit-exact from `submissions/exp10_mt_v2`
- kaggle SHA256: `{sha}`

## Reproduce

```bash
PYTHONPATH=. python scripts/package_exp10_mt_s2only.py
PYTHONPATH=. python scripts/verify_submission.py --dir submissions/exp10_mt_s2only
```
"""
    )

    ver = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_submission.py"), "--dir", str(DEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(ver.stdout[-5000:], flush=True)
    if ver.stderr:
        print(ver.stderr[-1500:], flush=True)

    gate_path = DEST / "gate15_report.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
    all_pass = ver.returncode == 0 and bool(gate.get("all_pass"))
    verdict = "READY_FOR_NEXT_UTC_SUBMIT" if all_pass else "HOLD_FAIL_GATES"
    summary = {
        "verdict": verdict,
        "allow_kaggle_submit": False,
        "kaggle_sha256": sha,
        "anchor_sha256": EXP05_SHA,
        "counts": counts,
        "sources": {
            "task1": "exp05_inductive",
            "task2": "exp10_mt_v2",
            "task3": "exp05_inductive",
        },
        "gate15": gate,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nverdict={verdict} sha={sha} ALLOW_KAGGLE_SUBMIT=False elapsed={summary['elapsed_s']:.1f}s")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
