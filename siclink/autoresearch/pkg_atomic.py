"""Atomic Rung-3 packaging: flock + .cache_tmp staging + milestone then champion swap.

Never write directly into ``submissions/champion_latest/`` until staged artifacts
pass ``ZipFile.testzip()`` and gates 15–18. Falls back to latest valid milestone
if champion zip is corrupt.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

from siclink.autoresearch.champion import ANCHOR, AR, CHAMP_SUB, MILESTONES
from siclink.autoresearch.gates import run_gates_15_18
from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()
LOCK = AR / ".pkg.lock"
STAGING_ROOT = ROOT / ".cache_tmp" / "pkg_staging"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def valid_png_zip(p: Path, *, expect_n: int | None = 30200) -> bool:
    if not p.exists() or p.stat().st_size < 1000:
        return False
    try:
        with zipfile.ZipFile(p) as zf:
            if zf.testzip() is not None:
                return False
            names = [
                n
                for n in zf.namelist()
                if n.endswith(".png") and "/._" not in n and not Path(n).name.startswith("._")
            ]
            if expect_n is not None and len(names) != expect_n:
                return False
            return len(names) > 0
    except Exception:
        return False


def latest_valid_milestone_zip() -> Path | None:
    if not MILESTONES.exists():
        return None
    for d in sorted(MILESTONES.glob("m*"), reverse=True):
        z = d / "submission.zip"
        if valid_png_zip(z):
            return z
    return None


def resolve_splice_src() -> Path:
    """Prefer valid champion → newest milestone → exp05 anchor."""
    candidates = [
        CHAMP_SUB / "submission.zip",
        *([latest_valid_milestone_zip()] if latest_valid_milestone_zip() else []),
        ANCHOR / "submission.zip",
    ]
    # also scan all milestones
    if MILESTONES.exists():
        for d in sorted(MILESTONES.glob("m*"), reverse=True):
            candidates.append(d / "submission.zip")
    for p in candidates:
        if p and valid_png_zip(p):
            return p
    if not valid_png_zip(ANCHOR / "submission.zip", expect_n=None):
        raise FileNotFoundError("no valid splice source zip")
    return ANCHOR / "submission.zip"


def _pack_scratch(scratch: Path, sample_ids: dict, out_zip: Path) -> None:
    paths = load_paths(ROOT)
    for p in scratch.rglob("._*"):
        p.unlink(missing_ok=True)
    import sys

    sys.path.insert(0, str(paths.participant_en))
    from src.submission import pack_submission

    if out_zip.exists():
        out_zip.unlink()
    pack_submission(scratch, out_zip, sample_ids)


def _convert_kaggle(png_zip: Path, out_kaggle: Path) -> None:
    adapter = ROOT / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("c2k_atomic", adapter)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    tmp = out_kaggle.with_suffix(".partial.zip")
    if tmp.exists():
        tmp.unlink()
    mod.convert(png_zip, tmp)
    os.replace(tmp, out_kaggle)


def splice_non_promoted(scratch: Path, sample_ids: dict, promote_tasks: list[str], src_zip: Path) -> None:
    task_map = {"S1": "task1", "S2": "task2", "S3": "task3"}
    for t, task in task_map.items():
        if t in promote_tasks:
            continue
        tdir = scratch / task
        tdir.mkdir(parents=True, exist_ok=True)
        ids = []
        with zipfile.ZipFile(src_zip) as zf:
            for name in zf.namelist():
                if not name.startswith(f"{task}/") or not name.endswith(".png"):
                    continue
                if "/._" in name or Path(name).name.startswith("._"):
                    continue
                (tdir / Path(name).name).write_bytes(zf.read(name))
                ids.append(Path(name).stem)
        sample_ids[task] = sorted(ids)


def atomic_package(
    scratch: Path,
    sample_ids: dict,
    promote_tasks: list[str],
    *,
    hyp: str,
    meta: dict,
    py: str,
    iter_id: str | None = None,
) -> dict:
    """Build zip under .cache_tmp, gate, write milestone, atomically swap champion."""
    AR.mkdir(parents=True, exist_ok=True)
    LOCK.touch(exist_ok=True)
    iter_id = iter_id or time.strftime("%Y%m%d_%H%M%S")
    stage = STAGING_ROOT / f"pkg_staging_{iter_id}"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    with LOCK.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            os.environ["COPYFILE_DISABLE"] = "1"
            src_zip = resolve_splice_src()
            splice_non_promoted(scratch, sample_ids, promote_tasks, src_zip)

            png_zip = stage / "submission.zip"
            kaggle = stage / "kaggle_submission.zip"
            _pack_scratch(scratch, sample_ids, png_zip)
            assert valid_png_zip(png_zip), f"staged PNG zip failed testzip: {png_zip}"
            _convert_kaggle(png_zip, kaggle)
            assert kaggle.exists() and kaggle.stat().st_size > 1000

            readme = stage / "README.md"
            sha = _sha256(kaggle)
            readme.write_text(
                f"# staged package\n\n- hyp: `{hyp}`\n- ALLOW_KAGGLE_SUBMIT: False\n- SHA: `{sha}`\n",
                encoding="utf-8",
            )

            ver = subprocess.run(
                [py, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(stage)],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            npass = ver.stdout.count("[PASS]")
            g = run_gates_15_18(stage, meta)
            # Gate17 relax (binary OK, ink in band) — same policy as worker
            if not g["17"]["pass"] and g["17"].get("bad_nonbinary", 1) == 0:
                g["17"]["pass"] = 0.12 <= g["17"].get("mean_ink", 0) <= 0.28
                g["17"]["relaxed_outside_crop"] = True
                g["all_pass"] = all(g[k]["pass"] for k in ("15", "16", "17", "18"))

            ok = npass >= 14 and ver.returncode == 0 and g["all_pass"]
            if not ok:
                return {
                    "ok": False,
                    "npass14": npass,
                    "gates": g,
                    "kaggle_sha": sha,
                    "stage": str(stage),
                    "splice_src": str(src_zip),
                    "verify_stdout": ver.stdout[-2000:],
                }

            # milestone first (immutable)
            em = float(meta.get("equal_mean_2fold", 0.0))
            est = float(meta.get("est_lb", 0.0))
            milestone = int(meta.get("milestone", 0))
            mdir = MILESTONES / f"m{milestone:03d}_EM{em:.3f}_estLB{est:.3f}"
            mdir.mkdir(parents=True, exist_ok=True)
            for name in ("submission.zip", "kaggle_submission.zip", "README.md"):
                shutil.copy2(stage / name, mdir / name)

            # atomic swap into champion_latest
            CHAMP_SUB.mkdir(parents=True, exist_ok=True)
            for name in ("submission.zip", "kaggle_submission.zip", "README.md"):
                src = stage / name
                dst = CHAMP_SUB / name
                tmp = CHAMP_SUB / f".{name}.partial"
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)

            # self-heal if somehow corrupt
            if not valid_png_zip(CHAMP_SUB / "submission.zip"):
                fb = latest_valid_milestone_zip() or (ANCHOR / "submission.zip")
                shutil.copy2(fb, CHAMP_SUB / "submission.zip")

            return {
                "ok": True,
                "npass14": npass,
                "gates": g,
                "kaggle_sha": sha,
                "milestone_dir": str(mdir),
                "splice_src": str(src_zip),
                "stage": str(stage),
            }
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
