#!/usr/bin/env python3
"""Full-bank S3 refit with hybrid Exact-OCF MBR; mice1 splice into exp09.

CV cleared: S3 EM 18.64, Δ=+0.72, z=6.85 (full Val-S3). mice2 splice failed →
keep champion/exp03 S3 for mice2 only.

ALLOW_KAGGLE_SUBMIT=False. Never uploads.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    PYTHONUNBUFFERED="1",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    FEAT,
    blend,
    load_raw,
    pick_device,
    soft_mbr,
)
from siclink.autoresearch.champion import FLOORS, load_champion, save_champion  # noqa: E402
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter  # noqa: E402
from siclink.features import iter_blocks, load_pictures  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, row_zscore  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.validation import build_fold_protocol  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp09_s3_hybrid_refit"
OUT.mkdir(parents=True, exist_ok=True)
SCRATCH = ROOT / ".cache_tmp" / "exp09_s3_hybrid_png"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
SRC_PKG = ROOT / "submissions" / "exp09_inductive"
DEST = ROOT / "submissions" / "exp09_s3_hybrid"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_hybrid_S(memo: ExactPairOCFMemo, G: int) -> np.ndarray:
    S = np.load(HYBRID)["S"].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(float(S[i, j]), float(v))
    np.fill_diagonal(S, 100.0)
    return S


def main() -> int:
    t0 = time.perf_counter()
    device = pick_device()
    log(f"device={device} hybrid S3 refit (mice1 splice only)")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    G = len(bin_pics)
    assert G == 2748
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_hybrid_S(memo, G)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    # train on all sessions (fold protocol blocks cover train sessions)
    proto = build_fold_protocol(root, fold=0, seed=0)
    cache_rg, cache_cz = {}, {}
    for key, block in proto["blocks"].items():
        raw = load_raw(key, block)
        cache_rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cache_cz[key] = soft_clip_np((raw - mu) / sd)
        log(f"cache {key} {raw.shape}")

    # CV-winning cfg
    tau, beta, top_m = 0.75, 0.25, 32
    models = {}
    for mouse in ("mice1", "mice2"):
        Xs_rg, Xs_cz, ys = [], [], []
        for key, block in proto["blocks"].items():
            if block.mouse != mouse or block.targets is None:
                continue
            Xs_rg.append(cache_rg[key])
            Xs_cz.append(cache_cz[key])
            ys.append(block.targets.astype(np.int64))
        Xrg = np.concatenate(Xs_rg, 0).astype(np.float32)
        Xcz = np.concatenate(Xs_cz, 0).astype(np.float32)
        y = np.concatenate(ys, 0)
        assert len(np.unique(y)) == 2748
        st = fit_whitened_centroids(Xrg, y, pca_dim=256)
        st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
        model_rg, classes, proto_rg = train_residual_adapter(
            embed_whitened(st, Xrg), y, targets, device=device, epochs=10
        )
        model_cz, _, proto_cz = train_residual_adapter(
            embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=8
        )
        hub = adapter_logits(
            model_rg, embed_whitened(st, Xrg[:: max(1, len(Xrg) // 3000)]), proto_rg, device
        ).mean(0)
        models[mouse] = dict(
            st=st, st_cz=st_cz, model_rg=model_rg, model_cz=model_cz,
            proto_rg=proto_rg, proto_cz=proto_cz, classes=classes, hub=hub,
        )
        log(f"trained {mouse}")

    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    (SCRATCH / "task3").mkdir(parents=True)

    sid2mouse = {}
    z = np.load(ROOT / ".cache_tmp" / "sid2mouse.npz")
    for s, m in zip(z["sid"].tolist(), z["mouse"].tolist()):
        sid2mouse[str(s)] = str(m)

    n_pred = {"mice1": 0, "mice2": 0}
    for block in iter_blocks(root, split="test", task="task3"):
        mouse = block.mouse
        # only decode mice1 with hybrid; mice2 filled from src later
        if mouse != "mice1":
            continue
        m = models[mouse]
        raw = load_raw(f"{mouse}/{block.session}", block)
        feats = rank_gauss_block(raw)
        feats_cz = soft_clip_np(
            (raw - raw.mean(0)) / np.where(raw.std(0) < 1e-6, 1.0, raw.std(0))
        )
        Zw = embed_whitened(m["st"], feats)
        Zw_cz = embed_whitened(m["st_cz"], feats_cz)
        Lrg = adapter_logits(m["model_rg"], Zw, m["proto_rg"], device)
        Lcz = adapter_logits(m["model_cz"], Zw_cz, m["proto_cz"], device)
        Llda = Zw @ m["st"]["centroids_n"].T
        Zi = row_zscore(csls_debias(blend([Lrg, Lcz, Llda]), beta=beta, hub_means=m["hub"]))
        pred = soft_mbr(Zi, m["classes"], S, tau=tau, top_m=top_m, K=64)
        for sid, pid in zip(block.sample_ids, pred):
            img = ((bin_pics[int(pid)] >= 128) * 255).astype(np.uint8)
            canvas = np.zeros((64, 64), np.uint8)
            canvas[11:54, 15:53] = img[11:54, 15:53]
            Image.fromarray(canvas).convert("L").save(SCRATCH / "task3" / f"{sid}.png")
            n_pred[mouse] += 1
        log(f"pred task3 {mouse}/{block.session} n={len(block)}")

    # Build working tree from exp09 (champion H1 S1/S2 + exp03 S3)
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)
    # unpack src PNG zip
    with zipfile.ZipFile(SRC_PKG / "submission.zip") as zf:
        zf.extractall(DEST / "_png")
    png_root = DEST / "_png"
    # overlay mice1 task3 hybrid preds
    n_over = 0
    for p in (SCRATCH / "task3").glob("test_task3_*.png"):
        if p.name.startswith("._"):
            continue
        shutil.copy2(p, png_root / "task3" / p.name)
        n_over += 1
    log(f"overlaid mice1 task3 pngs={n_over} (expected 10992)")
    assert n_over == 10992, n_over

    # pack
    sys.path.insert(0, str(ROOT / "sources" / "participant_package_en"))
    from src.submission import pack_submission

    sample_ids = {
        "task1": sorted(x.stem for x in (png_root / "task1").glob("*.png") if not x.name.startswith("._")),
        "task2": sorted(x.stem for x in (png_root / "task2").glob("*.png") if not x.name.startswith("._")),
        "task3": sorted(x.stem for x in (png_root / "task3").glob("*.png") if not x.name.startswith("._")),
    }
    assert len(sample_ids["task1"]) == 2720
    assert len(sample_ids["task2"]) == 5496
    assert len(sample_ids["task3"]) == 21984

    png_zip = DEST / "submission.zip"
    if png_zip.exists():
        png_zip.unlink()
    # pack from png_root layout
    for p in png_root.rglob("._*"):
        p.unlink(missing_ok=True)
    pack_submission(png_root, png_zip, sample_ids)

    import importlib.util

    adapter = ROOT / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("c2k", adapter)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    kag = DEST / "kaggle_submission.zip"
    tmp = DEST / "kaggle_submission.partial.zip"
    if tmp.exists():
        tmp.unlink()
    mod.convert(png_zip, tmp)
    os.replace(tmp, kag)
    sha = sha256(kag)

    readme = f"""# exp09_s3_hybrid — Exact-OCF MBR S3 mice1 splice

- git_sha: exp09-s3-hybrid-exact-ocf
- ALLOW_KAGGLE_SUBMIT: False
- Lever: hybrid Exact-OCF similarity MBR (not soft-IoU) on S3 **mice1 only**
- Full-fold CV: S3 EM **18.64**, Δ=+0.72, z=6.85 vs floor 17.92 (Val-S3=7224)
- mice2/S3: kept from champion/exp03 (splice failed on CV)
- S1/S2: unchanged from champion H1 Exact-OCF MBR
- kaggle SHA256: `{sha}`
- Prior LB: exp05=22.64 · exp08_TD=20.87 · est this ≈22.9–23.2

## Reproduce

```bash
export ALLOW_KAGGLE_SUBMIT=False
python scripts/run_exp09_exact_ocf_mbr.py   # CV gate
python scripts/run_exp09_s3_hybrid_refit.py # this package
python scripts/verify_kaggle_package.py --dir submissions/exp09_s3_hybrid
```
"""
    (DEST / "README.md").write_text(readme)

    # verify
    import subprocess

    ver = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(DEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(ver.stdout[-2500:], flush=True)
    if ver.returncode != 0:
        print(ver.stderr[-1000:], flush=True)
        log("VERIFY_FAIL")
        return 1

    # update champion metadata (package pointer) without forcing swap if verify only
    meta = {
        "lever": "hybrid_exact_ocf_mbr_s3_mice1",
        "sha256": sha,
        "cv": json.loads((ROOT / "runs" / "exp09_exact_ocf_mbr" / "summary.json").read_text())["tasks"]["S3"],
        "n_pred_mice1": n_pred["mice1"],
        "elapsed_sec": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
        "dest": str(DEST),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    # also refresh exp09_inductive pointer note
    log(f"DONE sha={sha[:16]}… elapsed={meta['elapsed_sec']:.0f}s")
    memo.save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
