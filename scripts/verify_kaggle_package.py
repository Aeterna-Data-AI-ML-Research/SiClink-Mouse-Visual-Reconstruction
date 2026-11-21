#!/usr/bin/env python3
"""14-point read-only Kaggle package auditor for submissions/exp03_inductive/."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default="submissions/exp03_inductive")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    paths = load_paths(ROOT)
    d = Path(args.dir)
    if not d.is_absolute():
        d = paths.root / d
    report = {"allow_kaggle_submit": False, "dir": str(d), "checks": {}, "pass_count": 0, "fail_count": 0}

    def add(name, ok, detail):
        report["checks"][name] = {"pass": bool(ok), "detail": detail}
        if ok:
            report["pass_count"] += 1
        else:
            report["fail_count"] += 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    png_zip = d / "submission.zip"
    kaggle_zip = d / "kaggle_submission.zip"
    readme = d / "README.md"

    # 1 archive layout
    bad_extra = []
    task_counts = {}
    if png_zip.exists():
        with zipfile.ZipFile(png_zip) as zf:
            names = zf.namelist()
            for n in names:
                if "/._" in n or n.endswith(".DS_Store") or n.startswith("._"):
                    bad_extra.append(n)
            for task in ("task1", "task2", "task3"):
                task_counts[task] = sum(1 for n in names if n.startswith(f"{task}/") and n.endswith(".png") and "/._" not in n)
        ok = task_counts.get("task1") == 2720 and task_counts.get("task2") == 5496 and task_counts.get("task3") == 21984 and not bad_extra
        add("1_submission_zip_layout", ok, {"counts": task_counts, "extra": bad_extra[:10], "n_extra": len(bad_extra)})
    else:
        add("1_submission_zip_layout", False, "missing submission.zip")

    # 2 kaggle zip untouched
    if kaggle_zip.exists():
        with zipfile.ZipFile(kaggle_zip) as zf:
            names = zf.namelist()
        sha = sha256_file(kaggle_zip)
        mb = kaggle_zip.stat().st_size / 1e6
        ok = names == ["submission.csv"] and mb < 500
        add("2_kaggle_zip_adapter_output", ok, {"names": names, "mb": mb, "sha256": sha})
        report["sha256_kaggle"] = sha
    else:
        add("2_kaggle_zip_adapter_output", False, "missing kaggle_submission.zip")

    # 3 CSV schema
    rows = []
    if kaggle_zip.exists():
        with zipfile.ZipFile(kaggle_zip) as zf:
            raw = zf.read("submission.csv")
        # no BOM
        has_bom = raw.startswith(b"\xef\xbb\xbf")
        text = raw.decode("utf-8")
        lines = text.splitlines()
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        fields = reader.fieldnames
        ok = fields == ["sample_id", "prediction"] and len(rows) == 30200 and len(lines) == 30201 and not has_bom
        add("3_csv_schema_linecount", ok, {"fields": fields, "n_rows": len(rows), "n_lines": len(lines), "bom": has_bom})
    else:
        add("3_csv_schema_linecount", False, "no csv")

    # 4 ID parity
    sample_csv = None
    for cand in paths.root.glob("**/sample_submission.csv"):
        sample_csv = cand
        break
    got_ids = {r["sample_id"] for r in rows}
    want_ids = set()
    if sample_csv and sample_csv.exists():
        want_ids = {r["sample_id"] for r in csv.DictReader(sample_csv.open())}
    # also from png zip
    png_ids = set()
    if png_zip.exists():
        with zipfile.ZipFile(png_zip) as zf:
            for n in zf.namelist():
                if n.endswith(".png") and "/._" not in n:
                    png_ids.add(Path(n).stem)
    ok = (not want_ids or got_ids == want_ids) and got_ids == png_ids and len(got_ids) == 30200
    add(
        "4_id_parity",
        ok,
        {
            "n_got": len(got_ids),
            "match_sample_csv": (got_ids == want_ids) if want_ids else None,
            "match_png_zip": got_ids == png_ids,
            "sample_csv": str(sample_csv) if sample_csv else None,
        },
    )

    # 5 cardinalities
    task_n = Counter(sid.split("_")[1] for sid in got_ids)  # task1 from test_task1_pic0 → wrong
    # better parse
    def task_of(sid):
        m = re.match(r"test_(task[123])_pic\d+", sid)
        return m.group(1) if m else "?"

    tc = Counter(task_of(s) for s in got_ids)
    # mouse unknown from id alone — check from catalog if available
    ok = tc.get("task1") == 2720 and tc.get("task2") == 5496 and tc.get("task3") == 21984
    add("5_task_cardinalities", ok, dict(tc))

    # 6 full decode sweep
    bad = []
    ink = []
    decoded = {}
    for i, r in enumerate(rows):
        try:
            blob = base64.b64decode(r["prediction"], validate=True)
            im = Image.open(io.BytesIO(blob))
            if im.format != "PNG" or im.mode != "L" or im.size != (64, 64):
                bad.append((r["sample_id"], "format"))
                continue
            arr = np.array(im)
            if arr.dtype != np.uint8:
                bad.append((r["sample_id"], "dtype"))
                continue
            ink.append(float((arr >= 128).mean()))
            decoded[r["sample_id"]] = arr
        except Exception as e:
            bad.append((r["sample_id"], str(e)))
            if len(bad) > 20:
                break
    add("6_full_base64_pil_decode", len(bad) == 0 and len(decoded) == 30200, {"n_ok": len(decoded), "n_bad": len(bad), "bad_head": bad[:5]})

    # 7 bit-exact parity sample
    maxdiff = []
    if png_zip.exists() and decoded:
        rng = np.random.default_rng(0)
        by_task = defaultdict(list)
        for sid in decoded:
            by_task[task_of(sid)].append(sid)
        sample = []
        for t in ("task1", "task2", "task3"):
            sample.extend(rng.choice(by_task[t], size=min(100, len(by_task[t])), replace=False).tolist())
        with zipfile.ZipFile(png_zip) as zf:
            for sid in sample:
                t = task_of(sid)
                with zf.open(f"{t}/{sid}.png") as f:
                    arr = np.array(Image.open(f))
                maxdiff.append(int(np.max(np.abs(arr.astype(int) - decoded[sid].astype(int)))))
        ok = len(maxdiff) == 300 and max(maxdiff) == 0
        add("7_bitexact_parity", ok, {"n": len(maxdiff), "max_abs_diff": max(maxdiff) if maxdiff else None})
    else:
        add("7_bitexact_parity", False, "skip")

    # 8 degenerate
    n_black = n_white = n_inv = 0
    for sid, arr in decoded.items():
        if arr.max() == 0:
            n_black += 1
        if arr.min() == 255:
            n_white += 1
        border = np.concatenate([arr[:4, :].ravel(), arr[-4:, :].ravel(), arr[:, :4].ravel(), arr[:, -4:].ravel()])
        if float(border.mean()) >= 1.0 and float((arr >= 128).mean()) > 0.5:
            # inverted heuristic: bright border
            n_inv += 1
    ink_arr = np.asarray(ink) if ink else np.array([0.0])
    ink_stats = {
        "min": float(ink_arr.min()),
        "p01": float(np.quantile(ink_arr, 0.01)),
        "mean": float(ink_arr.mean()),
        "p99": float(np.quantile(ink_arr, 0.99)),
        "max": float(ink_arr.max()),
        "train_pictures_ref": 0.195,
    }
    ok = n_black == 0 and n_white == 0
    add("8_no_degenerate", ok, {"n_black": n_black, "n_white": n_white, "n_inv_heuristic": n_inv, "ink": ink_stats})

    # 9 closed-set diversity task2/3 — approximate by grouping pic indices into 2748-sized blocks if possible
    # Without catalog mapping of sample→block, report unique preds among all task2/task3 via matching to bank? skip bank match;
    # use hash of prediction bytes uniqueness
    uniq_t2 = len({rows[i]["prediction"] for i, sid in enumerate(got_ids) if False})
    # rebuild from rows
    pred_by_task = defaultdict(set)
    for r in rows:
        pred_by_task[task_of(r["sample_id"])].add(r["prediction"])
    add(
        "9_closedset_diversity",
        len(pred_by_task.get("task2", ())) >= 1000 and len(pred_by_task.get("task3", ())) >= 2000,
        {t: len(s) for t, s in pred_by_task.items()},
    )

    # 10 open-set task1
    add(
        "10_task1_diversity",
        len(pred_by_task.get("task1", ())) >= 200,
        {"unique_pngs": len(pred_by_task.get("task1", ()))},
    )

    # 11 contact sheet
    try:
        cells = []
        rng = np.random.default_rng(1)
        for task in ("task1", "task2", "task3"):
            sids = [r["sample_id"] for r in rows if task_of(r["sample_id"]) == task]
            pick = rng.choice(sids, size=min(12, len(sids)), replace=False)
            for sid in pick:
                cells.append(decoded[sid])
        # 6x6 grid if 36
        n = min(36, len(cells))
        cells = cells[:n]
        rows_g = int(np.ceil(n / 6))
        grid = np.zeros((rows_g * 64, 6 * 64), np.uint8)
        for i, arr in enumerate(cells):
            r0, c0 = divmod(i, 6)
            grid[r0 * 64 : (r0 + 1) * 64, c0 * 64 : (c0 + 1) * 64] = arr
        spot = d / "spotcheck_grid.png"
        Image.fromarray(grid).save(spot)
        add("11_spotcheck_grid", spot.exists(), {"path": str(spot), "n": n})
    except Exception as e:
        add("11_spotcheck_grid", False, str(e))

    # 12 pareto from metrics
    metrics = paths.runs / "exp03_inductive" / "metrics.json"
    if metrics.exists():
        m = json.loads(metrics.read_text())
        pareto = m.get("pareto", {})
        add("12_pareto_gates", bool(pareto.get("pass_ge_18") or pareto.get("pass_ge_exp02")), pareto)
    else:
        add("12_pareto_gates", False, "missing metrics.json")

    # 13 README
    ok = readme.exists() and "git_sha" in readme.read_text() and "Reproduce" in readme.read_text()
    add("13_repro_readme", ok, {"exists": readme.exists()})

    # 14 upload lock
    add(
        "14_upload_lock",
        ALLOW_KAGGLE_SUBMIT is False,
        {"ALLOW_KAGGLE_SUBMIT": ALLOW_KAGGLE_SUBMIT, "note": "verifier does not submit"},
    )

    report["overall_pass"] = report["fail_count"] == 0
    out = d / "verification_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out} overall_pass={report['overall_pass']} {report['pass_count']}/14")
    if not report["overall_pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
