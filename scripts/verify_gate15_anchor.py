#!/usr/bin/env python3
"""Mandatory Gate 15 (anchor proximity) + Gate 16 (anti-hubness) vs live LB exp05.

HARD FAIL if any slot fails thresholds vs submissions/exp05_inductive (2f703a21…).
ALLOW_KAGGLE_SUBMIT=False — diagnose only, never uploads.
"""
from __future__ import annotations

import argparse
import hashlib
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
ANCHOR_DIR = ROOT / "submissions" / "exp05_inductive"
ANCHOR_PNG = ANCHOR_DIR / "submission.zip"
ANCHOR_KAG = ANCHOR_DIR / "kaggle_submission.zip"
EXP05_SHA = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"
N_PER_SLOT = 120

# Hard Gate 15 floors (vs exp05 live LB winner)
THRESH = {
    "task3/mice1": {"identical": 1.0, "mean_ocf": 100.0},
    "task3/mice2": {"identical": 1.0, "mean_ocf": 100.0},
    "task1/mice1": {"identical": None, "mean_ocf": 35.0},
    "task1/mice2": {"identical": None, "mean_ocf": 35.0},
    "task2/mice1": {"identical": None, "mean_ocf": 40.0},
    "task2/mice2": {"identical": None, "mean_ocf": 40.0},
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def unique_glyphs(arrs: list[np.ndarray]) -> tuple[int, float]:
    hashes = [hashlib.sha256(a.tobytes()).hexdigest()[:16] for a in arrs]
    c = Counter(hashes)
    return len(c), max(c.values()) / max(len(hashes), 1)


def evaluate(new_png: Path, *, n_per_slot: int = N_PER_SLOT) -> dict:
    assert ANCHOR_KAG.exists(), ANCHOR_KAG
    sha = sha256_file(ANCHOR_KAG)
    assert sha == EXP05_SHA, f"anchor SHA {sha} != {EXP05_SHA}"
    assert sha.startswith("2f703a21")

    anchor = load_png_zip(ANCHOR_PNG)
    new = load_png_zip(new_png)
    assert len(new) == 30200, len(new)
    data_root = resolve_official_root(cache_tmp=True, repo=ROOT)
    sm = sid_to_mouse(data_root)
    rng = np.random.default_rng(0)

    by: dict[tuple[str, str], list] = defaultdict(list)
    for (task, fname), arr in new.items():
        sid = fname.replace(".png", "")
        mouse = sm.get(sid, "?")
        by[(task, mouse)].append((sid, arr, anchor[(task, fname)]))

    rows = []
    all_pass = True
    print(f"{'slot':16s} | identical | mean_OCF | unique | max_f | ink    | PASS/FAIL")
    print("-" * 78)
    for (task, mouse), items in sorted(by.items()):
        slot = f"{task}/{mouse}"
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
        mean_ocf = float(np.mean(scores))
        uniq, max_f = unique_glyphs([x for _, x, _ in items])
        ink = float(np.mean([(x >= 128).mean() for _, x, _ in items]))

        thr = THRESH.get(slot, {"identical": None, "mean_ocf": 0.0})
        ok = mean_ocf + 1e-9 >= float(thr["mean_ocf"])
        if thr["identical"] is not None:
            ok = ok and abs(ident - float(thr["identical"])) < 1e-9
        # Gate 16 on closed-set halves (~2748)
        if task in ("task2", "task3") and len(items) >= 2000:
            if uniq < 450 or max_f >= 0.025:
                ok = False
        if not ok:
            all_pass = False
        flag = "PASS" if ok else "FAIL"
        print(
            f"{slot:16s} | {ident:9.3f} | {mean_ocf:8.2f} | {uniq:6d} | {max_f:5.3f} | {ink:6.4f} | {flag}"
        )
        rows.append(
            {
                "slot": slot,
                "identical": ident,
                "mean_ocf_vs_anchor": mean_ocf,
                "unique_glyphs": uniq,
                "max_freq": max_f,
                "ink": ink,
                "n": len(items),
                "threshold_ocf": thr["mean_ocf"],
                "threshold_identical": thr["identical"],
                "pass": ok,
            }
        )

    return {
        "all_pass": all_pass,
        "anchor_sha256": sha,
        "n_per_slot": n_per_slot,
        "slots": rows,
        "allow_kaggle_submit": False,
        "gate17_ignored": True,
        "note": "Gate17 border ignored (exp05 live champion has border ink)",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True, help="submissions/<pkg> directory")
    ap.add_argument("--n-per-slot", type=int, default=N_PER_SLOT)
    args = ap.parse_args()
    d = args.dir if args.dir.is_absolute() else ROOT / args.dir
    png = d / "submission.zip"
    kag = d / "kaggle_submission.zip"
    assert png.exists(), png
    assert kag.exists(), kag
    print(f"Gate15+16 vs exp05 ({EXP05_SHA[:16]}…) for {d}")
    print(f"ALLOW_KAGGLE_SUBMIT={ALLOW_KAGGLE_SUBMIT}")
    rep = evaluate(png, n_per_slot=args.n_per_slot)
    out = d / "gate15_report.json"
    out.write_text(json.dumps(rep, indent=2))
    print(f"\nwrote {out} all_pass={rep['all_pass']}")
    return 0 if rep["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
