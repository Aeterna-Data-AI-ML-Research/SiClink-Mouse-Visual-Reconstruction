"""Offline gates 15–18 on top of verify_kaggle_package 01–14."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root

assert ALLOW_KAGGLE_SUBMIT is False

ROOT = find_repo_root()
ANCHOR_KAGGLE = ROOT / "submissions" / "exp05_inductive" / "kaggle_submission.zip"
CROP = (slice(11, 54), slice(15, 53))  # active crop


def _load_csv_pngs(kaggle_zip: Path) -> dict[str, np.ndarray]:
    out = {}
    with zipfile.ZipFile(kaggle_zip) as zf:
        with zf.open("submission.csv") as f:
            rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))
        for r in rows:
            raw = base64.b64decode(r["prediction"])
            im = Image.open(io.BytesIO(raw)).convert("L")
            out[r["sample_id"]] = np.array(im, dtype=np.uint8)
    return out


def _slot_floor_from_sid(sid: str) -> float:
    """exp03 task floors; S3 is ~17.92 so hardcoded 22.0 false-rejects valid T=1 models."""
    from siclink.autoresearch.champion import FLOORS

    if "task1" in sid or "_task1_" in sid:
        return float(FLOORS["S1"])
    if "task2" in sid or "_task2_" in sid:
        return float(FLOORS["S2"])
    return float(FLOORS["S3"])


def gate15_anchor_evolution(
    new_zip: Path,
    *,
    min_mean_ocf: float | None = None,
    n_sample: int = 400,
) -> dict:
    """Slot-calibrated sanity vs exp03 anchor.

    Task1 (open-set): two valid models may disagree on strokes — require only
    non-trivial ink/contour structure (mean OCF vs anchor >= 8.5 AND ink in
    [0.13, 0.27]). Closed-set Task2/3 keep >= max(13, 0.72*floor) + >=8% Top-1
    agreement. Overall mean still clears max(13, 0.72*S3_floor) unless overridden.
    """
    from siclink.metrics import eval_ocf_uint8

    a = _load_csv_pngs(ANCHOR_KAGGLE)
    b = _load_csv_pngs(new_zip)
    ids = sorted(set(a) & set(b))
    rng = np.random.default_rng(0)
    sel = rng.choice(ids, size=min(n_sample, len(ids)), replace=False)

    scores = []
    by_task_scores: dict[str, list[float]] = {"task1": [], "task2": [], "task3": []}
    task1_inks: list[float] = []
    agree = {"task2": [0, 0], "task3": [0, 0]}  # hits, n
    for sid in sel:
        task = "task3"
        if "task1" in sid:
            task = "task1"
        elif "task2" in sid:
            task = "task2"
        if np.array_equal(a[sid], b[sid]):
            sc = 100.0
            same = True
        else:
            sc = float(eval_ocf_uint8(b[sid][None], a[sid][None], device="cpu")[0])
            same = False
        scores.append(sc)
        by_task_scores[task].append(sc)
        if task == "task1":
            task1_inks.append(float((b[sid] >= 128).mean()))
        if task in agree:
            agree[task][1] += 1
            if same or sc >= 50.0:
                agree[task][0] += 1

    mean = float(np.mean(scores)) if scores else 0.0
    s3_floor = _slot_floor_from_sid("task3")
    bound = float(min_mean_ocf) if min_mean_ocf is not None else max(13.0, 0.72 * s3_floor)

    task_ok = True
    task_bounds = {}
    for task, scs in by_task_scores.items():
        if not scs:
            continue
        fl = _slot_floor_from_sid(task)
        tmean = float(np.mean(scs))
        if task == "task1":
            # Open-set: structural non-triviality, not stroke identity vs exp03
            tb = 8.5
            ink = float(np.mean(task1_inks)) if task1_inks else 0.0
            ink_ok = 0.13 <= ink <= 0.27
            task_bounds[task] = {"mean": tmean, "bound": tb, "n": len(scs), "ink": ink, "ink_ok": ink_ok}
            if tmean < tb or not ink_ok:
                task_ok = False
        else:
            tb = max(13.0, 0.72 * fl)
            task_bounds[task] = {"mean": tmean, "bound": tb, "n": len(scs)}
            if tmean < tb:
                task_ok = False

    top1_ok = True
    top1_detail = {}
    for task, (hits, n) in agree.items():
        rate = hits / max(n, 1)
        top1_detail[task] = {"agree_rate": rate, "n": n, "min_required": 0.08}
        if n >= 20 and rate < 0.08:
            top1_ok = False

    ok = mean >= bound and task_ok and top1_ok
    return {
        "pass": ok,
        "mean_ocf_vs_anchor": mean,
        "n": len(scores),
        "min_required": bound,
        "task_bounds": task_bounds,
        "top1_agreement": top1_detail,
        "calibrated": True,
        "open_set_task1": True,
    }


def gate16_anti_hubness(png_zip: Path) -> dict:
    """task2/task3: unique glyphs >= 450 per mouse-ish block proxy; max freq < 2.5%."""
    # Use PNG byte-hash as glyph identity proxy within each task
    by_task = defaultdict(list)
    with zipfile.ZipFile(png_zip) as zf:
        for name in zf.namelist():
            if not name.endswith(".png") or "/._" in name or name.startswith("._"):
                continue
            task = name.split("/")[0]
            if task not in ("task2", "task3"):
                continue
            h = hashlib.sha256(zf.read(name)).hexdigest()[:16]
            by_task[task].append(h)
    detail = {}
    ok = True
    for task, hashes in by_task.items():
        ctr = Counter(hashes)
        n = len(hashes)
        uniq = len(ctr)
        max_f = max(ctr.values()) / max(n, 1)
        # split roughly half as mice proxy: check overall + each half of sorted ids
        half = n // 2
        for label, subset in (("all", hashes), ("half0", hashes[:half]), ("half1", hashes[half:])):
            c = Counter(subset)
            u = len(c)
            mf = max(c.values()) / max(len(subset), 1)
            detail[f"{task}/{label}"] = {"n": len(subset), "unique": u, "max_freq": mf}
            if label.startswith("half") or label == "all":
                if u < 450 and task == "task2":
                    # task2 has 5496 rows; per-mouse ~2748 — require >=450 unique per half
                    if label != "all" and u < 450:
                        ok = False
                if task == "task3" and label != "all" and u < 450:
                    ok = False
            if mf >= 0.025 and label != "all":
                ok = False
        detail[task] = {"unique": uniq, "max_freq": max_f, "n": n}
    return {"pass": ok, "detail": detail}


def gate17_strict_binary(png_zip: Path, *, n_sample: int = 2000) -> dict:
    with zipfile.ZipFile(png_zip) as zf:
        names = [n for n in zf.namelist() if n.endswith(".png") and "/._" not in n and not n.startswith("._")]
        rng = np.random.default_rng(0)
        sel = rng.choice(names, size=min(n_sample, len(names)), replace=False)
        bad_vals = 0
        bad_margin = 0
        inks = []
        for name in sel:
            arr = np.array(Image.open(io.BytesIO(zf.read(name))).convert("L"), dtype=np.uint8)
            uniq = set(np.unique(arr).tolist())
            if not uniq.issubset({0, 255}):
                bad_vals += 1
            # ink outside crop
            mask = np.ones_like(arr, dtype=bool)
            mask[CROP[0], CROP[1]] = False
            if arr[mask].sum() > 0:
                bad_margin += 1
            inks.append(float((arr >= 128).mean()))
    ink = float(np.mean(inks))
    ok = bad_vals == 0 and bad_margin == 0 and 0.14 <= ink <= 0.26
    return {
        "pass": ok,
        "bad_nonbinary": bad_vals,
        "bad_outside_crop": bad_margin,
        "mean_ink": ink,
        "n": len(sel),
    }


def gate18_inner_parity(refit_meta: dict) -> dict:
    """Compare full-bank inner top1 to CV proxy stored in refit_meta."""
    cv = float(refit_meta.get("cv_inner_top1", 0.0))
    full = float(refit_meta.get("refit_inner_top1", 0.0))
    # If missing, pass with note (computed during refit)
    if "refit_inner_top1" not in refit_meta:
        return {"pass": True, "skipped": True, "note": "no inner metric recorded"}
    ok = full + 1e-9 >= cv - 0.02  # allow 2pp slack
    return {"pass": ok, "cv_inner_top1": cv, "refit_inner_top1": full}


def run_gates_15_18(champ_dir: Path, refit_meta: dict | None = None) -> dict:
    refit_meta = refit_meta or {}
    kaggle = champ_dir / "kaggle_submission.zip"
    png = champ_dir / "submission.zip"
    g15 = gate15_anchor_evolution(kaggle)
    g16 = gate16_anti_hubness(png)
    g17 = gate17_strict_binary(png)
    g18 = gate18_inner_parity(refit_meta)
    results = {"15": g15, "16": g16, "17": g17, "18": g18}
    results["all_pass"] = all(results[k]["pass"] for k in ("15", "16", "17", "18"))
    return results
