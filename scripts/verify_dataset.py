#!/usr/bin/env python3
"""Verify demo/official datasets against competition schema and counts."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import iter_blocks, load_catalog, load_pictures
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

EXPECTED_META = {
    "window_ms": 250,
    "sample_rate_hz": 30000,
    "image_size": [64, 64],
    "time_rule": "rising_interval_halves_cap250_round_end",
}

OFFICIAL_COUNTS = {
    ("train", "train"): {"samples": 87936, "blocks": 8, "trials": 1},
    ("test", "task1"): {"samples": 2720, "blocks": 8, "trials": 20},
    ("test", "task2"): {"samples": 5496, "blocks": 2, "trials": 4},
    ("test", "task3"): {"samples": 21984, "blocks": 8, "trials": 1},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_root(name: str, root: Path, *, strict_official: bool) -> dict:
    out: dict = {"name": name, "root": str(root), "ok": True, "errors": [], "warnings": []}
    if not root.exists():
        out["ok"] = False
        out["errors"].append("missing root")
        return out
    cat_path = root / "catalog.json"
    if not cat_path.exists():
        out["ok"] = False
        out["errors"].append("missing catalog.json")
        return out
    out["catalog_sha256"] = sha256_file(cat_path)
    out["catalog_bytes"] = cat_path.stat().st_size
    cat = load_catalog(root)
    for k, v in EXPECTED_META.items():
        if cat.get(k) != v:
            out["errors"].append(f"meta {k}: got {cat.get(k)} expected {v}")
            out["ok"] = False
    out["meta"] = {k: cat.get(k) for k in list(EXPECTED_META) + ["stimulus_ms"]}

    # aggregate blocks
    agg = {}
    units = {}
    for b in cat["blocks"]:
        key = (b["split"], b.get("task", b["split"]))
        agg.setdefault(key, {"samples": 0, "blocks": 0})
        agg[key]["samples"] += int(b["n_samples"])
        agg[key]["blocks"] += 1
        units.setdefault(b["mouse"], set()).add(int(b["n_units"]))
    out["agg"] = {f"{a}/{b}": v for (a, b), v in agg.items()}
    out["units"] = {m: sorted(v) for m, v in units.items()}

    # probe trials from NPZ
    trial_check = {}
    for block in iter_blocks(root):
        key = (block.split, block.task)
        ntr = block.n_trials_per_sample()
        trial_check.setdefault(key, []).append(
            {"mouse": block.mouse, "session": block.session, "min": int(ntr.min()), "max": int(ntr.max())}
        )
    out["trial_probe"] = {f"{a}/{b}": v for (a, b), v in trial_check.items()}

    if strict_official:
        for key, exp in OFFICIAL_COUNTS.items():
            got = agg.get(key)
            if got is None:
                out["errors"].append(f"missing {key}")
                out["ok"] = False
                continue
            if got["samples"] != exp["samples"] or got["blocks"] != exp["blocks"]:
                out["errors"].append(f"{key} samples/blocks {got} != {exp}")
                out["ok"] = False
            # trial uniformity
            for row in trial_check.get(key, []):
                if row["min"] != exp["trials"] or row["max"] != exp["trials"]:
                    out["errors"].append(f"{key} trials {row} != {exp['trials']}")
                    out["ok"] = False
        if out["units"].get("mice1") != [134]:
            out["errors"].append(f"mice1 units {out['units'].get('mice1')}")
            out["ok"] = False
        if out["units"].get("mice2") != [78]:
            out["errors"].append(f"mice2 units {out['units'].get('mice2')}")
            out["ok"] = False
        pics = load_pictures(root)
        out["pictures_shape"] = list(pics.shape)
        if pics.shape != (2748, 64, 64) or pics.dtype != np.uint8:
            out["errors"].append(f"pictures shape/dtype {pics.shape} {pics.dtype}")
            out["ok"] = False
        # task2 sessions
        t2_sess = {e["session"] for e in cat["blocks"] if e.get("task") == "task2"}
        if t2_sess != {"session5"}:
            out["errors"].append(f"task2 sessions {t2_sess}")
            out["ok"] = False
    else:
        pics = load_pictures(root)
        out["pictures_shape"] = list(pics.shape)
        out["warnings"].append("demo mode: official count asserts skipped")

    # file sizes
    files = [p for p in root.rglob("*") if p.is_file() and not p.name.startswith("._")]
    out["n_files"] = len(files)
    out["total_bytes"] = int(sum(p.stat().st_size for p in files))
    return out


def env_info() -> dict:
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as e:  # noqa: BLE001
        info["torch"] = f"unavailable: {e}"
    return info


def main() -> int:
    paths = load_paths(ROOT)
    report = {
        "allow_kaggle_submit": ALLOW_KAGGLE_SUBMIT,
        "env": env_info(),
        "datasets": {
            "demo": verify_root("demo", paths.demo, strict_official=False),
            "official": verify_root("official", paths.official, strict_official=True),
        },
    }
    out = paths.reports / "dataset_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: {"ok": v.get("ok"), "errors": v.get("errors")} for k, v in report["datasets"].items()}, indent=2))
    print(f"wrote {out}")
    ok = all(report["datasets"][k]["ok"] for k in ("demo", "official"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
