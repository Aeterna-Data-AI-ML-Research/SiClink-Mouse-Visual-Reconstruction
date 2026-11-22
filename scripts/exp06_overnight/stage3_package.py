#!/usr/bin/env python3
"""Stage 3: Pareto splice, bit-exact fallback, 14-pt verify, MORNING_BRIEF.md."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COPYFILE_DISABLE"] = "1"

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    ANCHOR_KAGGLE,
    ANCHOR_PNG,
    ANCHOR_SHA_PREFIX,
    FLOORS,
    LB_BRIDGE,
    OUT,
    SUB,
    dump_json,
    equal_mean,
    load_json,
    log,
    setup,
    sha256_file,
    update_state,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False
PY = sys.executable


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def package_bitexact() -> dict:
    SUB.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ANCHOR_PNG, SUB / "submission.zip")
    shutil.copy2(ANCHOR_KAGGLE, SUB / "kaggle_submission.zip")
    src_spot = ROOT / "submissions" / "exp05_inductive" / "spotcheck_grid.png"
    if src_spot.exists():
        shutil.copy2(src_spot, SUB / "spotcheck_grid.png")
    for p in SUB.glob("._*"):
        p.unlink(missing_ok=True)
    return {
        "kaggle_sha256": sha256_file(SUB / "kaggle_submission.zip"),
        "identical_to_exp05": sha256_file(SUB / "kaggle_submission.zip").startswith(ANCHOR_SHA_PREFIX),
    }


def write_readme(decisions: dict) -> None:
    (SUB / "README.md").write_text(
        f"""# exp06_inductive (overnight Pareto package)

- git_sha: `{git_sha()}`
- ALLOW_KAGGLE_SUBMIT: False
- Overnight tournament: `runs/exp06_overnight/`
- Default package: bit-exact exp05 (LB 22.63617) for any task that missed floors+stability

## Reproduce

```bash
caffeinate -dimsu env COPYFILE_DISABLE=1 MPLBACKEND=Agg PYTORCH_ENABLE_MPS_FALLBACK=1 \\
  PYTHONPATH="$(pwd)" /Users/mz/.venvs/siclink/bin/python scripts/run_overnight_exp06.py
python scripts/verify_kaggle_package.py --dir submissions/exp06_inductive
```

## Decisions
```json
{__import__('json').dumps(decisions, indent=2)}
```
""",
        encoding="utf-8",
    )


def write_morning_brief(meta: dict) -> Path:
    s1 = load_json(OUT / "stage1_metrics.json", {}) or {}
    s2 = load_json(OUT / "stage2_forward.json", {}) or {}
    s0 = load_json(OUT / "stage0.json", {}) or {}
    decisions = meta["decisions"]
    pkg = meta["package"]
    heads = s1.get("heads", {})

    def row(name, d):
        if not d:
            return f"| {name} | — | — | — | — |"
        s1v = d.get("S1", {})
        s2v = d.get("S2", {})
        s3v = d.get("S3", {})
        em = d.get("equal_mean", {})
        return (
            f"| {name} | {s1v.get('two_fold', float('nan')):.5f} | {s2v.get('two_fold', float('nan')):.5f} | "
            f"{s3v.get('two_fold', float('nan')):.5f} | {em.get('two_fold', float('nan')):.5f} |"
        )

    # Go/No-Go
    any_promo = any(d.get("promoted") for d in decisions.values())
    if any_promo:
        go = "CONDITIONAL GO — inductive head beat a floor; review fold tables before submit"
        est_lb = "recompute from promoted 2-fold + 2.13 bridge"
    else:
        go = "NO-GO for *new* pixels — ship only if you want a redundant bit-exact re-upload of 22.63617"
        est_lb = "22.63617 (identical zip)"

    sk = s1.get("transductive_sinkhorn", {})

    text = f"""# exp06 overnight — MORNING BRIEF

- Finished: {time.strftime('%Y-%m-%d %H:%M:%S %Z')}
- Git: `{git_sha()}`
- **Recommendation: {go}**
- Estimated Public LB: **{est_lb}**
- Calibration bridge used: 2-fold EM → LB **+{LB_BRIDGE:.5f}**
- `ALLOW_KAGGLE_SUBMIT=False` (no auto-submit)

## Package

- Dir: `submissions/exp06_inductive/`
- SHA256: `{pkg.get('kaggle_sha256')}`
- Bit-exact exp05 prefix `2f703a21…`: **{pkg.get('identical_to_exp05')}**
- Verifier: **{meta.get('verifier_pass_count', '?')}/14** (rc={meta.get('verifier_rc')})
- pytest_rc: {meta.get('pytest_rc')}
- sources_dirty: {meta.get('sources_dirty')}

## Shipped heads

| Task | Winner | Promoted | 2-fold |
|---|---|---|---:|
| task1 / S1 | {decisions['S1']['winner']} | {decisions['S1']['promoted']} | {decisions['S1'].get('two_fold', float('nan')):.5f} |
| task2 / S2 | {decisions['S2']['winner']} | {decisions['S2']['promoted']} | {decisions['S2'].get('two_fold', float('nan')):.5f} |
| task3 / S3 | {decisions['S3']['winner']} | {decisions['S3']['promoted']} | {decisions['S3'].get('two_fold', float('nan')):.5f} |

## 2-Fold Mean table (Strictly Inductive)

| Head | S1 | S2 | S3 | EM |
|---|---:|---:|---:|---:|
| exp03 floor | {FLOORS['S1']:.5f} | {FLOORS['S2']:.5f} | {FLOORS['S3']:.5f} | {FLOORS['equal_mean']:.5f} |
{row('H0_soft', heads.get('H0_soft'))}
{row('H1_ExactOCF_MBR', heads.get('H1_exact_mbr'))}
{row('H2_HuberSNR', heads.get('H2_huber_snr'))}
{row('H3_S3_Shrink', heads.get('H3_shrink'))}
| Stage2 Forward V1 | falsify={s2.get('falsify')} skipped_full={s2.get('skipped_full')} | | | |

## Fold-0 / Fold-1 detail (best inductive heads live in `stage1_metrics.json`)

See `runs/exp06_overnight/stage1_fold0.json` and `stage1_fold1.json` for per-mouse H0–H4.

## H4 Sinkhorn audit (Transductive — NOT packaged)

```json
{__import__('json').dumps(sk, indent=2)}
```

Compliance: Sinkhorn uses unlabeled block statistics → tag **transductive**; only strictly inductive heads eligible for `exp06_inductive`.

## Overnight exceptions / timeouts

```json
{__import__('json').dumps(meta.get('stage_status', {}), indent=2)}
```

Stage0 memo_n={s0.get('memo_n')} exact_filled={s0.get('exact_filled_new')}

## Manual submit (ONLY after unlock + your approval)

```bash
kaggle competitions submit -c siclink-mouse-visual-reconstruction-bci-challenge \\
  -f submissions/exp06_inductive/kaggle_submission.zip \\
  -m 'exp06_overnight Pareto'
```
"""
    path = OUT / "MORNING_BRIEF.md"
    path.write_text(text, encoding="utf-8")
    return path


def main() -> int:
    setup()
    t0 = time.perf_counter()
    update_state(stage="3", status="running")
    log("=== Stage 3 package start ===")

    s1 = load_json(OUT / "stage1_metrics.json", {}) or {}
    s2 = load_json(OUT / "stage2_forward.json", {}) or {}
    promo = s1.get("promotion", {})
    # Merge stage2 — none promoted unless falsify+fusion cleared (currently not)
    decisions = {
        "S1": promo.get("S1", {"winner": "exp03_floor", "promoted": False, "two_fold": FLOORS["S1"]}),
        "S2": promo.get("S2", {"winner": "exp03_floor", "promoted": False, "two_fold": FLOORS["S2"]}),
        "S3": promo.get("S3", {"winner": "exp03_floor", "promoted": False, "two_fold": FLOORS["S3"]}),
    }
    # Overnight safety: without full 87936 refit artifacts, force bit-exact for any "promoted" CV-only head
    for k, d in decisions.items():
        if d.get("promoted") and d.get("winner") != "exp03_floor":
            d["cv_promoted"] = True
            d["promoted"] = False
            d["winner"] = "exp03_floor"
            d["note"] = "CV interest only — no full-bank refit overnight; shipping bit-exact exp05"

    pkg = package_bitexact()
    write_readme(decisions)

    ver = subprocess.run(
        [PY, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(SUB)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    try:
        pt = subprocess.run([PY, "-m", "pytest", "-q", "--tb=line"], cwd=ROOT, capture_output=True, text=True, timeout=180)
        pytest_rc = pt.returncode
    except Exception as e:
        pytest_rc = -1
        pt = type("X", (), {"stdout": "", "stderr": str(e)})()
    gst = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    sources_dirty = any(line[3:].startswith("sources/") for line in gst.splitlines())

    pass_count = ver.stdout.count("[PASS]")
    meta = {
        "decisions": decisions,
        "package": pkg,
        "verifier_rc": ver.returncode,
        "verifier_pass_count": pass_count,
        "verifier_tail": (ver.stdout + ver.stderr)[-2500:],
        "pytest_rc": pytest_rc,
        "sources_dirty": sources_dirty,
        "stage_status": load_json(OUT / "state.json", {}),
        "elapsed_sec": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
        "git_sha": git_sha(),
        "expected_lb_if_bitexact": 22.63617,
        "stage2_falsify": s2.get("falsify"),
    }
    dump_json(OUT / "stage3_metrics.json", meta)
    brief = write_morning_brief(meta)
    update_state(stage="3", status="done", package=pkg, decisions=decisions)
    log(f"=== Stage 3 done verifier={pass_count}/14 sha={pkg['kaggle_sha256'][:16]}… brief={brief} ===")
    print(brief.read_text(encoding="utf-8")[:2500], flush=True)
    return 0 if ver.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
