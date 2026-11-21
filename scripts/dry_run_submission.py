#!/usr/bin/env python3
"""Offline packaging + adapter dry-run (NO Kaggle upload by default).

Demo:     python scripts/dry_run_submission.py
Official: python scripts/dry_run_submission.py --official

Official artifacts land in ``submissions/exp00_inductive_baseline/`` (gitignored).
PNG staging uses ``tempfile.TemporaryDirectory`` on local ``/tmp`` with
``COPYFILE_DISABLE=1`` to avoid AppleDouble ``._*`` races on network volumes.
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.features import (  # noqa: E402
    apply_feature_weights,
    compact_v1_features,
    iter_blocks,
    load_pictures,
    snr_weights_from_fit,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths  # noqa: E402
from siclink.postprocess import ACTIVE_CROP, PostParams, apply_postprocess, binarize_glyphs  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False
os.environ["COPYFILE_DISABLE"] = "1"


def _write_pngs(folder: Path, sample_ids, images_u8: np.ndarray):
    folder.mkdir(parents=True, exist_ok=True)
    for sid, img in zip(sample_ids, images_u8):
        arr = np.asarray(img, dtype=np.uint8)
        Image.fromarray(arr).convert("L").save(folder / f"{sid}.png")


def _fit_per_mouse(root: Path) -> dict:
    """Compact block-zscored features + cosine prototypes + Ridge M1 (v2)."""
    from sklearn.covariance import LedoitWolf
    from sklearn.decomposition import PCA

    pics = load_pictures(root)
    bin_pics = binarize_glyphs(pics)
    blocks = iter_blocks(root, split="train")
    by_mouse: dict[str, list] = {}
    for block in blocks:
        feats = compact_v1_features(block, standardize_block=True)
        if block.targets is None:
            continue
        by_mouse.setdefault(block.mouse, []).append((feats, block.targets.astype(np.int64)))

    states = {"bin_pics": bin_pics, "mice": {}}
    r0, r1, c0, c1 = ACTIVE_CROP
    for mouse, parts in by_mouse.items():
        X = np.concatenate([p[0] for p in parts], 0).astype(np.float32)
        y = np.concatenate([p[1] for p in parts], 0)
        if len(X) > 20000:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(X), size=20000, replace=False)
            X, y = X[idx], y[idx]
        # PCA + LW whitening prototypes
        d = min(256, X.shape[0] - 1, X.shape[1])
        pca = PCA(n_components=d, random_state=0)
        Z = pca.fit_transform(X).astype(np.float32)
        resid = []
        for c in np.unique(y):
            zc = Z[y == c]
            resid.append(zc - zc.mean(0, keepdims=True))
        R = np.concatenate(resid, 0)
        lw = LedoitWolf().fit(R.astype(np.float64))
        evals, evecs = np.linalg.eigh(lw.covariance_)
        W = (evecs * (1.0 / np.sqrt(np.clip(evals, 1e-6, None)))) @ evecs.T
        W = W.astype(np.float32)
        Zw = (Z @ W).astype(np.float32)
        classes = np.unique(y)
        cents = np.stack([Zw[y == c].mean(0) for c in classes]).astype(np.float32)
        Cn = cents / (np.linalg.norm(cents, axis=1, keepdims=True) + 1e-8)
        # M1 ridge on SVD crop
        crop = bin_pics[y][:, r0:r1, c0:c1].reshape(len(y), -1).astype(np.float32) / 255.0
        mean = crop.mean(0, keepdims=True)
        xc = crop - mean
        k = min(96, xc.shape[0] - 1, xc.shape[1])
        _, _, vt = np.linalg.svd(xc, full_matrices=False)
        basis = vt[:k].astype(np.float32)
        Zimg = (xc @ basis.T).astype(np.float32)
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.array([1e2, 1e3, 1e4, 5e4])))
        model.fit(X, Zimg)
        states["mice"][mouse] = {
            "pca": pca,
            "W": W,
            "classes": classes,
            "centroids_n": Cn,
            "model": model,
            "basis": basis,
            "mean": mean,
            "box": (r0, r1, c0, c1),
        }
        print(f" fitted {mouse} n={len(X)} F={X.shape[1]} pca={d}", flush=True)
    return states


def _predict_block(states, block, post: PostParams) -> np.ndarray:
    st = states["mice"][block.mouse]
    # Always featurize this block (test sessions share names with train — do not reuse train cache)
    X = compact_v1_features(block, standardize_block=True)
    assert len(X) == len(block), (X.shape, len(block), block.mouse, block.session, block.task)
    Z = st["pca"].transform(X).astype(np.float32)
    Zw = (Z @ st["W"]).astype(np.float32)
    Zn = Zw / (np.linalg.norm(Zw, axis=1, keepdims=True) + 1e-8)
    top1 = st["classes"][(Zn @ st["centroids_n"].T).argmax(1)]
    bank = states["bin_pics"][top1]
    if block.task in ("task2", "task3"):
        return bank
    # Task1 open-set: prototype kNN into seen bank (beats blurry M1 on Fold-0)
    return bank


def _validate_kaggle_zip(kaggle_zip: Path, sample_csv: Path | None, n_expect: int) -> dict:
    import random

    report = {"ok": True, "errors": [], "n_rows": 0, "ink_checks": {}, "has_appledouble": False}
    with zipfile.ZipFile(kaggle_zip) as zf:
        names = zf.namelist()
        if any(n.startswith("._") or "/._" in n for n in names):
            report["ok"] = False
            report["has_appledouble"] = True
            report["errors"].append("AppleDouble ._* entries present")
        if names.count("submission.csv") != 1 or "submission.csv" not in names:
            report["ok"] = False
            report["errors"].append(f"expected single submission.csv, got {names}")
            return report
        with zf.open("submission.csv") as raw:
            rows = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline="")))
    report["n_rows"] = len(rows)
    if not rows or set(rows[0].keys()) != {"sample_id", "prediction"}:
        report["ok"] = False
        report["errors"].append("bad columns")
    if len(rows) != n_expect:
        report["ok"] = False
        report["errors"].append(f"row count {len(rows)} != {n_expect}")
    ids = [r["sample_id"] for r in rows]
    if len(ids) != len(set(ids)):
        report["ok"] = False
        report["errors"].append("duplicate sample_id")

    if sample_csv and sample_csv.exists():
        with sample_csv.open() as f:
            expect_ids = [r["sample_id"] for r in csv.DictReader(f)]
        if ids != expect_ids:
            report["ok"] = False
            report["errors"].append("sample_id mismatch vs sample_submission.csv")

    sample = random.Random(0).sample(rows, k=min(100, len(rows)))
    inks = []
    for r in sample:
        raw = base64.b64decode(r["prediction"])
        with Image.open(io.BytesIO(raw)) as im:
            if im.mode != "L" or im.size != (64, 64):
                report["ok"] = False
                report["errors"].append(f"bad image {r['sample_id']}")
                break
            arr = np.array(im)
            buf = io.BytesIO()
            Image.fromarray(arr).convert("L").save(buf, format="PNG")
            with Image.open(io.BytesIO(buf.getvalue())) as im2:
                if not np.array_equal(arr, np.array(im2)):
                    report["ok"] = False
                    report["errors"].append(f"png roundtrip fail {r['sample_id']}")
                    break
            ink = float((arr >= 128).mean())
            inks.append(ink)
            if arr.max() == 0:
                report["ok"] = False
                report["errors"].append(f"all-black {r['sample_id']}")
    if inks:
        report["ink_checks"] = {
            "n": len(inks),
            "mean": float(np.mean(inks)),
            "min": float(np.min(inks)),
            "max": float(np.max(inks)),
            "within_08_35_frac": float(np.mean([(0.08 <= x <= 0.35) for x in inks])),
        }
        if report["ink_checks"]["mean"] < 0.08 or report["ink_checks"]["mean"] > 0.35:
            report["ok"] = False
            report["errors"].append(f"mean ink {report['ink_checks']['mean']} outside [0.08,0.35]")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--cache-tmp", action="store_true", default=True)
    ap.add_argument("--out-name", type=str, default=None, help="subdir under submissions/")
    args = ap.parse_args()
    assert ALLOW_KAGGLE_SUBMIT is False
    os.environ["COPYFILE_DISABLE"] = "1"

    paths = load_paths(ROOT)
    if args.official:
        from siclink.paths import resolve_official_root

        root = resolve_official_root(cache_tmp=args.cache_tmp, repo=ROOT)
    else:
        root = paths.demo
    out_name = args.out_name or ("exp00_v2_inductive" if args.official else "dry_run_exp00")
    out = paths.root / "submissions" / out_name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print("Fitting per-mouse inductive hybrids…", flush=True)
    states = _fit_per_mouse(root)
    post = PostParams("hard", theta=0.5)

    with tempfile.TemporaryDirectory(prefix="siclink_png_", dir="/tmp") as tmp:
        tmp_root = Path(tmp) / "png_root"
        sample_ids_by_task = {"task1": [], "task2": [], "task3": []}
        print("Predicting test blocks into", tmp_root, flush=True)
        for task in ("task1", "task2", "task3"):
            blocks = iter_blocks(root, split="test", task=task)
            preds_all, ids_all = [], []
            for block in blocks:
                pred = _predict_block(states, block, post)
                preds_all.append(pred)
                ids_all.extend([str(s) for s in block.sample_ids])
            images = np.concatenate(preds_all, 0) if preds_all else np.zeros((0, 64, 64), np.uint8)
            if len(images) and images.max() == 0:
                images[:] = states["bin_pics"].mean(0).round().astype(np.uint8)
            _write_pngs(tmp_root / task, ids_all, images)
            sample_ids_by_task[task] = ids_all
            print(f"  {task}: {len(ids_all)}", flush=True)

        n_total = sum(len(v) for v in sample_ids_by_task.values())
        sys.path.insert(0, str(paths.participant_en))
        from src.submission import pack_submission

        png_zip = out / "submission.zip"
        if png_zip.exists():
            png_zip.unlink()
        pack_submission(tmp_root, png_zip, sample_ids_by_task)
        print(f"Wrote {png_zip} ({png_zip.stat().st_size/1e6:.2f} MB)", flush=True)

    report = {
        "allow_kaggle_submit": False,
        "official": args.official,
        "n_total": n_total,
        "png_zip_mb": png_zip.stat().st_size / 1e6,
        "ALLOW_KAGGLE_SUBMIT": False,
    }

    kaggle_zip = out / "kaggle_submission.zip"
    if kaggle_zip.exists():
        kaggle_zip.unlink()

    if args.official and n_total == 30200:
        import importlib.util

        adapter = paths.root / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"
        spec = importlib.util.spec_from_file_location("convert_to_kaggle", adapter)
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        # convert in /tmp then copy final zip to submissions (avoid AppleDouble on volume mid-write)
        with tempfile.TemporaryDirectory(prefix="siclink_kaggle_", dir="/tmp") as tmp2:
            tmp_out = Path(tmp2) / "kaggle_submission.zip"
            mod.convert(png_zip, tmp_out)
            shutil.copy2(tmp_out, kaggle_zip)
        cands = list(paths.root.glob("**/sample_submission.csv"))
        sample_csv = cands[0] if cands else None
        report["validator"] = _validate_kaggle_zip(kaggle_zip, sample_csv, 30200)
        report["kaggle_zip_mb"] = kaggle_zip.stat().st_size / 1e6
    else:
        with zipfile.ZipFile(kaggle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["sample_id", "prediction"])
            with zipfile.ZipFile(png_zip) as src:
                for task in ("task1", "task2", "task3"):
                    for sid in sample_ids_by_task[task]:
                        raw = src.read(f"{task}/{sid}.png")
                        w.writerow([sid, base64.b64encode(raw).decode("ascii")])
            zf.writestr("submission.csv", buf.getvalue())
        report["validator"] = _validate_kaggle_zip(kaggle_zip, None, n_total)
        report["note"] = "demo/partial dry-run"
        report["kaggle_zip_mb"] = kaggle_zip.stat().st_size / 1e6

    report["elapsed_sec"] = time.perf_counter() - t0
    (out / "dry_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (paths.root / "reports" / "dry_run_submission.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["validator"]["ok"]:
        raise SystemExit(f"Dry-run validation failed: {report['validator']['errors']}")


if __name__ == "__main__":
    main()
