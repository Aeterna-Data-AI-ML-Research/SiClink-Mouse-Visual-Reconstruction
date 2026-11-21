"""Canonical path resolution from configs/paths.yaml."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False


def find_repo_root(start: Path | None = None) -> Path:
    start = (start or Path.cwd()).resolve()
    for cand in [start, *start.parents]:
        if (cand / "configs" / "paths.yaml").exists() and (cand / "AGENTS.md").exists():
            return cand
    raise FileNotFoundError(f"Could not locate repo root from {start}")


def _volume_cache_root() -> Path:
    """Always use the data volume — never system ``/tmp`` (disk sleep / full root)."""
    alt = find_repo_root() / ".cache_tmp" / "siclink_data_cache"
    alt.mkdir(parents=True, exist_ok=True)
    return alt


def tmp_cache_root() -> Path:
    return _volume_cache_root()


# Compatibility aliases
TMP_CACHE_ROOT = _volume_cache_root()
TMP_OFFICIAL_CACHE = TMP_CACHE_ROOT / "official_dataset"


def ensure_volume_tmpdir() -> Path:
    """Point process TMPDIR at ``.cache_tmp/tmpdir`` (MPS / OMP scratch)."""
    d = find_repo_root() / ".cache_tmp" / "tmpdir"
    d.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(d)
    os.environ["TMP"] = str(d)
    os.environ["TEMP"] = str(d)
    os.environ["COPYFILE_DISABLE"] = "1"
    return d


@dataclass(frozen=True)
class RepoPaths:
    root: Path
    demo: Path
    official: Path
    participant_en: Path
    kaggle_adapter: Path
    runs: Path
    submissions: Path
    reports: Path
    raw: Path

    def data_root(self, use_official: bool) -> Path:
        return self.official if use_official else self.demo


def load_paths(repo: Path | None = None) -> RepoPaths:
    root = (repo or find_repo_root()).resolve()
    cfg: dict[str, Any] = yaml.safe_load((root / "configs" / "paths.yaml").read_text(encoding="utf-8"))
    data = cfg["data"]
    sources = cfg["sources"]
    outputs = cfg["outputs"]
    return RepoPaths(
        root=root,
        demo=root / data["demo"],
        official=root / data["official"],
        participant_en=root / sources["participant_en"],
        kaggle_adapter=root / sources["kaggle_adapter"],
        runs=root / outputs["runs"],
        submissions=root / outputs["submissions"],
        reports=root / "reports",
        raw=root / Path(data["raw_zip"]).parent,
    )


def ensure_official_tmp_cache(
    *,
    repo: Path | None = None,
    force: bool = False,
) -> Path:
    """Read-through sync of ``data/official_dataset`` → ``/tmp/siclink_data_cache/official_dataset``.

    Protects long runs from ``/Volumes/pics`` disk sleep/unmount. Never commit this cache.
    Sets ``COPYFILE_DISABLE=1`` to avoid AppleDouble ``._*`` files.
    """
    os.environ["COPYFILE_DISABLE"] = "1"
    paths = load_paths(repo)
    src = paths.official
    dst = tmp_cache_root() / "official_dataset"
    marker = dst / "catalog.json"
    if force or not marker.exists():
        dst.mkdir(parents=True, exist_ok=True)
        # rsync is faster/safer than shutil.copytree on large NPZ trees
        cmd = [
            "rsync",
            "-a",
            "--delete",
            "--exclude=._*",
            f"{src}/",
            f"{dst}/",
        ]
        subprocess.run(cmd, check=True)
    if not (dst / "catalog.json").exists():
        raise FileNotFoundError(f"Official tmp cache missing catalog.json at {dst}")
    return dst


def resolve_official_root(*, cache_tmp: bool = False, repo: Path | None = None) -> Path:
    """Return official dataset root, optionally from local ``/tmp`` cache."""
    if cache_tmp:
        return ensure_official_tmp_cache(repo=repo)
    return load_paths(repo).official


def copy_small_artifact_to_repo(src: Path, dest: Path) -> Path:
    """Copy a small final JSON/zip from ``/tmp`` back onto the repo volume."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return dest
