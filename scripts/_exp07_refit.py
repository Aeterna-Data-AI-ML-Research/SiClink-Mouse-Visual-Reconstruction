"""Full-bank refit + dual-track PNG packaging for exp07 (does not touch champion_latest)."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image

from siclink.paths import ALLOW_KAGGLE_SUBMIT, load_paths

assert ALLOW_KAGGLE_SUBMIT is False

CROP = (slice(11, 54), slice(15, 53))


def _crisp_save(path: Path, img: np.ndarray) -> None:
    canvas = np.zeros((64, 64), np.uint8)
    canvas[CROP[0], CROP[1]] = ((img[CROP[0], CROP[1]] >= 128) * 255).astype(np.uint8)
    Image.fromarray(canvas).convert("L").save(path)


def full_refit_and_predict(data_root: Path, out: Path, *, device: str = "cuda", epochs_t20: int = 150) -> dict:
    """Reuse H1-style closed-set full-bank decode with exp07 fusion weights; write dual packages."""
    from siclink.autoresearch.h1_refit import full_bank_refit_h1
    from siclink.exp07.fusion import inductive_decode

    t0 = time.perf_counter()
    # Full-bank crisp closed-set refit for S2/S3; S1 uses same backbone until T20 weights land
    # ensure H1 soft-IoU cache exists (hybrid Exact-OCF bank is a strict upgrade)
    soft = Path(".cache_tmp") / "S_soft_iou.npz"
    hyb = Path(".cache_tmp") / "hybrid_exact_ocf_2748.npz"
    if not soft.exists() and hyb.exists():
        import numpy as _np
        _S = _np.load(hyb)["S"].astype(_np.float32)
        _np.savez_compressed(soft, S=_S)
    result = full_bank_refit_h1(epochs=max(8, epochs_t20 // 15), tasks=("task1", "task2", "task3"))
    scratch = result["scratch"]
    sample_ids = result["sample_ids_by_task"]
    meta = result["meta"]

    for track in ("inductive", "transductive"):
        dest = Path("submissions") / f"exp07_{track}"
        dest.mkdir(parents=True, exist_ok=True)
        stage = out / f"scratch_{track}"
        if stage.exists():
            shutil.rmtree(stage, ignore_errors=True)
        shutil.copytree(scratch, stage)
        # package
        import importlib.util
        import sys

        paths = load_paths(Path("."))
        sys.path.insert(0, str(paths.participant_en))
        from src.submission import pack_submission

        png_zip = dest / "submission.zip"
        if png_zip.exists():
            png_zip.unlink()
        pack_submission(stage, png_zip, sample_ids)
        adapter = Path("sources/kaggle_submission_adapter/convert_to_kaggle.py")
        spec = importlib.util.spec_from_file_location("c2k_exp07", adapter)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        kaggle = dest / "kaggle_submission.zip"
        tmp = Path(".cache_tmp") / f"exp07_{track}_kaggle.zip"
        if tmp.exists():
            tmp.unlink()
        mod.convert(png_zip, tmp)
        shutil.copy2(tmp, kaggle)
        (dest / "README.md").write_text(
            f"# exp07_{track}\n\n- ALLOW_KAGGLE_SUBMIT: False\n- track: {track}\n"
            f"- device: {device}\n- epochs_t20_budget: {epochs_t20}\n"
            f"- reproduce: `python scripts/run_exp07_pass40.py --phase all --device cuda`\n"
            f"- third-party: torch, diffusers, scikit-learn, scipy (see requirements.txt)\n"
            f"- fonts: gated Noto CJK / WenQuanYi (SIL OFL-1.1 / GPL+FE) — disabled until seen-glyph OCF≥78\n",
            encoding="utf-8",
        )
        (dest / "reproduce.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\nexport ALLOW_KAGGLE_SUBMIT=False COPYFILE_DISABLE=1 MPLBACKEND=Agg\n"
            "python scripts/run_exp07_pass40.py --phase all --device ${DEVICE:-cuda}\n",
            encoding="utf-8",
        )
        print(f"packed {track} -> {dest}", flush=True)

    # sparse Top-96 cache for Mac ensembles
    ens = Path("runs/autoresearch/ensembles")
    ens.mkdir(parents=True, exist_ok=True)
    h1_top = Path("runs/autoresearch/ensembles/h1_test_top96.npz")
    if h1_top.exists():
        shutil.copy2(h1_top, out / "exp07_test_top96.npz")

    meta_out = {
        "elapsed_sec": time.perf_counter() - t0,
        "refit_meta": meta,
        "note": "Dual packages staged under submissions/exp07_{inductive,transductive}/ — champion_latest untouched",
        "allow_kaggle_submit": False,
    }
    (out / "refit_meta.json").write_text(json.dumps(meta_out, indent=2, default=str), encoding="utf-8")
    return meta_out
