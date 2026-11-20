"""Canonical path resolution from configs/paths.yaml."""

from __future__ import annotations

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
