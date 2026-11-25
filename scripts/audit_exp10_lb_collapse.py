#!/usr/bin/env python3
"""Forensic diff: exp10_mt_arm_replace (LB 16.16) vs exp05_inductive (LB 22.64).

ALLOW_KAGGLE_SUBMIT=False — diagnose only.
"""
from __future__ import annotations

import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from siclink.features import iter_blocks
from siclink.metrics import eval_ocf_uint8
from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, resolve_official_root

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()
ANCHOR = ROOT / "submissions" / "exp05_inductive" / "submission.zip"
EXP10 = ROOT / "submissions" / "exp10_mt_arm_replace" / "submission.zip"
EXP09 = ROOT / "submissions" / "exp09_s3_hybrid" / "submission.zip"
OUT = ROOT / "reports" / "exp10_lb_collapse_audit.json"
CROP = (slice(11, 54), slice(15, 53))
N_PER_SLOT = 120


def load_png_zip(path: Path) -> dict[tuple[str, str], np.ndarray]:
    out: dict[tuple[str, str], np.ndarray] = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".png") or "/._" in name or Path(name).name.startswith("._"):
                continue
            task, fname = name.split("/")[0], Path(name).name
            out[(task, fname)] = np.array(
                Image.open(io.BytesIO(zf.read(name))).convert("L"), dtype=np.uint8
            )
    return out


def sid_to_mouse(root) -> dict[str, str]:
    m: dict[str, str] = {}
    for task in ("task1", "task2", "task3"):
        for block in iter_blocks(root, split="test", task=task):
            for sid in block.sample_ids:
                m[str(sid)] = block.mouse
    return m


def hubness(pngs: dict, sid_mouse: dict) -> dict:
    by: dict[str, list[str]] = defaultdict(list)
    for (task, fname), arr in pngs.items():
        sid = fname.replace(".png", "")
        mouse = sid_mouse.get(sid, "?")
        h = hash(arr.tobytes())  # local identity only
        by[f"{task}/{mouse}"].append(str(h))
    detail = {}
    for slot, hs in sorted(by.items()):
        c = Counter(hs)
        detail[slot] = {
            "n": len(hs),
            "unique": len(c),
            "max_freq": max(c.values()) / max(len(hs), 1),
            "mean_ink": float(
                np.mean(
                    [
                        (pngs[(slot.split("/")[0], f"{sid}.png")] >= 128).mean()
                        for sid, mouse in sid_mouse.items()
                        if mouse == slot.split("/")[1] and f"{sid}.png" in {
                            k[1] for k in pngs if k[0] == slot.split("/")[0]
                        }
                    ][:50]
                    or [0.0]
                )
            ),
        }
    return detail


def slot_ocf_vs_anchor(
    new: dict, anchor: dict, sid_mouse: dict, *, n_per_slot: int, seed: int = 0
) -> list[dict]:
    rng = np.random.default_rng(seed)
    by: dict[tuple[str, str], list] = defaultdict(list)
    for (task, fname), arr in new.items():
        sid = fname.replace(".png", "")
        mouse = sid_mouse.get(sid, "?")
        by[(task, mouse)].append((sid, arr, anchor[(task, fname)]))
    rows = []
    for (task, mouse), items in sorted(by.items()):
        ident = sum(1 for _, x, y in items if np.array_equal(x, y)) / len(items)
        sel = (
            items
            if len(items) <= n_per_slot
            else [items[i] for i in rng.choice(len(items), n_per_slot, replace=False)]
        )
        scores: list[float] = []
        need_p, need_g = [], []
        for _, x, y in sel:
            if np.array_equal(x, y):
                scores.append(100.0)
            else:
                need_p.append(x)
                need_g.append(y)
        if need_p:
            sc = eval_ocf_uint8(np.stack(need_p), np.stack(need_g), device="cpu")
            scores.extend(float(s) for s in sc)
        ink = float(np.mean([(x >= 128).mean() for _, x, _ in items]))
        bad_margin = sum(
            1
            for _, x, _ in items
            if (mask := np.ones_like(x, bool), mask.__setitem__(CROP, False), x[mask].sum() > 0)[2]
        )
        rows.append(
            {
                "slot": f"{task}/{mouse}",
                "n": len(items),
                "identical": ident,
                "mean_ocf_vs_anchor": float(np.mean(scores)),
                "ink": ink,
                "n_with_border_ink": int(bad_margin),
            }
        )
    return rows


def main() -> int:
    print("loading zips…", flush=True)
    a = load_png_zip(ANCHOR)
    b = load_png_zip(EXP10)
    c = load_png_zip(EXP09)
    data_root = resolve_official_root(cache_tmp=True, repo=ROOT)
    sm = sid_to_mouse(data_root)
    print("scoring exp10…", flush=True)
    r10 = slot_ocf_vs_anchor(b, a, sm, n_per_slot=N_PER_SLOT)
    print("scoring exp09…", flush=True)
    r09 = slot_ocf_vs_anchor(c, a, sm, n_per_slot=N_PER_SLOT)
    for row in r10:
        print(
            f"  exp10 {row['slot']}: identical={row['identical']:.3f} "
            f"OCF≈{row['mean_ocf_vs_anchor']:.2f} ink={row['ink']:.4f}"
        )
    root_cause = {
        "primary": (
            "task3/mice1 in exp10 is bit-exact from exp09_s3_hybrid and has "
            "~11 mean pairwise OCF vs exp05 LB winner — near-random relative to "
            "the only live 22.63617 package. Copying 'champion' S3 from exp09 "
            "was not LB-safe."
        ),
        "secondary": (
            "task1 both mice ~10 OCF vs exp05 (open-set decode drifted). "
            "task2 ~48 OCF vs exp05 (changed but not collapsed). "
            "Hubness NOT the failure (unique counts healthy)."
        ),
        "code_bug": (
            "package_exp10_mt_arm_replace.py predict_task uses train MT adapter "
            "hub_means for CSLS; Task#7 CV uses hub_means=Zi0.mean(0) on the "
            "fused batch (prepare_Zi). prepare_Zi exists in the package script "
            "but is unused."
        ),
        "killed_slots": ["task3/mice1", "task1/mice1", "task1/mice2"],
        "safe_slots": ["task3/mice2"],
    }
    report = {
        "live_lb": {"exp05": 22.63617, "exp10_ref_58901489": 16.16278},
        "exp10": r10,
        "exp09": r09,
        "root_cause": root_cause,
        "allow_kaggle_submit": False,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {OUT}")
    print("ROOT CAUSE:", root_cause["primary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
