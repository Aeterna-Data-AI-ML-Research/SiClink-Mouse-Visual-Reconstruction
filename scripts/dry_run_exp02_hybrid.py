#!/usr/bin/env python3
"""Offline 30,200 package for exp02_hybrid_mbr (exp00 whitened + Top-24 MBR).

Uses Fold-0 fusion recipe without uploading. ALLOW_KAGGLE_SUBMIT=False.
PNG staging under .cache_tmp (volume), not system /tmp.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import compact_v1_features, iter_blocks, load_pictures  # noqa: E402
from siclink.ocf_approx import build_glyph_pair_matrix, mbr_select, zscore_logits  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, ensure_volume_tmpdir, load_paths, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False


def _import_exp00():
    import importlib.util

    path = ROOT / "scripts" / "run_exp00_v2.py"
    spec = importlib.util.spec_from_file_location("run_exp00_v2", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _validate_kaggle_zip(kaggle_zip: Path, sample_csv: Path | None, expected_n: int) -> dict:
    report = {"ok": True, "errors": [], "n_rows": 0}
    with zipfile.ZipFile(kaggle_zip) as zf:
        names = zf.namelist()
        if "submission.csv" not in names:
            return {"ok": False, "errors": ["missing submission.csv"], "n_rows": 0}
        with zf.open("submission.csv") as f:
            text = io.TextIOWrapper(f, encoding="utf-8")
            rows = list(csv.DictReader(text))
    report["n_rows"] = len(rows)
    if len(rows) != expected_n:
        report["ok"] = False
        report["errors"].append(f"expected {expected_n} rows, got {len(rows)}")
    if sample_csv and sample_csv.exists():
        want = {r["sample_id"] for r in csv.DictReader(sample_csv.open())}
        got = {r["sample_id"] for r in rows}
        if want != got:
            report["ok"] = False
            report["errors"].append("sample_id set mismatch vs sample_submission.csv")
    inks = []
    for r in rows[:64]:
        raw = base64.b64decode(r["prediction"])
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.array(im.convert("L"))
        if arr.shape != (64, 64):
            report["ok"] = False
            report["errors"].append(f"bad shape {r['sample_id']}")
            break
        inks.append(float((arr >= 128).mean()))
        if arr.max() == 0:
            report["ok"] = False
            report["errors"].append(f"all-black {r['sample_id']}")
            break
    if inks:
        report["ink_mean"] = float(np.mean(inks))
    return report


def main():
    ensure_volume_tmpdir()
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true", default=True)
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False

    paths = load_paths(ROOT)
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    out = paths.root / "submissions" / "exp02_inductive"
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = paths.root / ".cache_tmp" / "exp02"
    stage = cache_dir / "dry_run_png"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)

    t0 = time.perf_counter()
    exp00 = _import_exp00()
    pics = load_pictures(root)
    bin_pics = binarize_glyphs(pics)
    S_pair = build_glyph_pair_matrix(bin_pics, cache_path=cache_dir / "S_pair_2748.npz")

    # Fit per-mouse on all train blocks
    states = {}
    for mouse in ("mice1", "mice2"):
        Xs, ys = [], []
        for block in iter_blocks(root, split="train"):
            if block.mouse != mouse or block.targets is None:
                continue
            feats = compact_v1_features(block, standardize_block=True)
            Xs.append(feats)
            ys.append(block.targets.astype(np.int64))
        X = np.concatenate(Xs, 0).astype(np.float32)
        y = np.concatenate(ys, 0)
        if len(X) > 25000:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(X), 25000, replace=False)
            X, y = X[idx], y[idx]
        st = exp00._fit_whitened_prototypes(X, y, pca_dim=256)
        states[mouse] = st
        print(f"fit {mouse} classes={len(st['classes'])} X={X.shape}", flush=True)

    sample_ids_by_task = {"task1": [], "task2": [], "task3": []}
    for task, T in (("task1", 20), ("task2", 4), ("task3", 1)):
        blocks = iter_blocks(root, split="test", task=task)
        ids_all, imgs = [], []
        for block in blocks:
            feats = compact_v1_features(block, standardize_block=True)
            st = states[block.mouse]
            Xe = exp00._embed(st, feats)
            L = Xe @ st["centroids_n"].T
            # MBR over seen train classes
            pred = mbr_select(zscore_logits(L), S_pair, gallery_ids=st["classes"], tau=1.0, top_m=24)
            imgs.append(bin_pics[pred])
            ids_all.extend([str(s) for s in block.sample_ids])
            print(f"  {task} {block.mouse}/{block.session} n={len(block)}", flush=True)
        images = np.concatenate(imgs, 0) if imgs else np.zeros((0, 64, 64), np.uint8)
        task_dir = stage / task
        task_dir.mkdir(parents=True, exist_ok=True)
        for sid, img in zip(ids_all, images):
            Image.fromarray(img).convert("L").save(task_dir / f"{sid}.png")
        sample_ids_by_task[task] = ids_all
        print(f"{task}: {len(ids_all)}", flush=True)

    n_total = sum(len(v) for v in sample_ids_by_task.values())
    # strip AppleDouble junk before pack_submission name-set check
    for p in stage.rglob("._*"):
        p.unlink(missing_ok=True)
    sys.path.insert(0, str(paths.participant_en))
    from src.submission import pack_submission

    png_zip = out / "submission.zip"
    if png_zip.exists():
        png_zip.unlink()
    pack_submission(stage, png_zip, sample_ids_by_task)

    kaggle_zip = out / "kaggle_submission.zip"
    if kaggle_zip.exists():
        kaggle_zip.unlink()
    adapter = paths.root / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"
    import importlib.util

    spec = importlib.util.spec_from_file_location("convert_to_kaggle", adapter)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    tmp_out = cache_dir / "kaggle_submission_tmp.zip"
    if tmp_out.exists():
        tmp_out.unlink()
    mod.convert(png_zip, tmp_out)
    shutil.copy2(tmp_out, kaggle_zip)

    cands = list(paths.root.glob("**/sample_submission.csv"))
    sample_csv = cands[0] if cands else None
    report = {
        "allow_kaggle_submit": False,
        "pipeline": "exp02_hybrid_mbr_exp00+MBR_pack",
        "official": True,
        "n_total": n_total,
        "png_zip_mb": png_zip.stat().st_size / 1e6,
        "kaggle_zip_mb": kaggle_zip.stat().st_size / 1e6,
        "validator": _validate_kaggle_zip(kaggle_zip, sample_csv, 30200 if args.official else n_total),
        "elapsed_sec": time.perf_counter() - t0,
        "note": "Packaged with exp00 whitened + Top-24 MBR (S1/S2/S3). No Kaggle upload.",
    }
    (out / "dry_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (paths.root / "reports" / "dry_run_exp02_hybrid.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["validator"]["ok"]:
        raise SystemExit(f"validation failed: {report['validator']['errors']}")


if __name__ == "__main__":
    main()
