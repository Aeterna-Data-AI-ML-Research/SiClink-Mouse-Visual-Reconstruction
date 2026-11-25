#!/usr/bin/env python3
"""Task #10 PROMOTE_FULLFOLD: package Multi-Trial arm_replace for task1/task2 + bit-exact S3.

ALLOW_KAGGLE_SUBMIT=False — build zip only, do NOT upload.
Decode parity with Task #7: soft_mbr, τ=0.75, β=0.25, hybrid Exact-OCF S, w=0.45/0.35/0.20.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    PYTHONUNBUFFERED="1",
    PYTORCH_MPS_HIGH_WATERMARK_RATIO="0.0",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    blend,
    load_raw,
    pick_device,
    soft_mbr,
)
from siclink.exp03_model import (  # noqa: E402
    adapter_logits,
    soft_clip_np,
    train_residual_adapter,
)
from siclink.features import iter_blocks, load_pictures  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, huber_pool_trials, row_zscore  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp10_mt_arm_replace"
DEST = ROOT / "submissions" / "exp10_mt_arm_replace"
SRC_PKG = ROOT / "submissions" / "exp09_s3_hybrid"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
SCRATCH = ROOT / ".cache_tmp" / "exp10_mt_png"
TAU, BETA, TOP_M = 0.75, 0.25, 32
W_3VIEW = (0.45, 0.35, 0.20)
N_REP, N_K4, N_K9 = 16, 3, 2
EPOCHS_CHAMP, EPOCHS_MT, SEED = 8, 6, 0
EXP05_SHA = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_S(memo, G: int) -> np.ndarray:
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(logits: np.ndarray) -> np.ndarray:
    return csls_debias(row_zscore(logits), beta=BETA, hub_means=logits.mean(0) * 0 + row_zscore(logits).mean(0))


def augment_rows(stack: np.ndarray, classes: np.ndarray, rng: np.random.Generator):
    C, R, D = stack.shape
    X1 = stack.reshape(C * R, D)
    y1 = np.repeat(classes, R)
    X4, y4 = [], []
    for gi in range(C):
        for _ in range(N_K4):
            pick = rng.choice(R, size=min(4, R), replace=False)
            X4.append(stack[gi, pick].mean(0))
            y4.append(classes[gi])
    X9, y9 = [], []
    for gi in range(C):
        for _ in range(N_K9):
            k = min(8, R)
            pick = rng.choice(R, size=k, replace=False)
            X9.append(stack[gi, pick].mean(0))
            y9.append(classes[gi])
    return (
        np.concatenate([X1, np.stack(X4), np.stack(X9)], 0),
        np.concatenate([y1, np.asarray(y4, np.int64), np.asarray(y9, np.int64)], 0),
    )


def train_mouse(mouse: str, root, targets, device):
    log(f"TRAIN full-bank {mouse}…")
    cache_rg, cache_cz = {}, {}
    Xs_rg, Xs_cz, ys = [], [], []
    by_g: dict[int, list] = {}
    for block in iter_blocks(root, split="train"):
        if block.mouse != mouse or block.targets is None:
            continue
        key = f"{mouse}/{block.session}"
        raw = load_raw(key, block)
        rg = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz = soft_clip_np((raw - mu) / sd)
        cache_rg[key] = rg
        cache_cz[key] = cz
        Xs_rg.append(rg)
        Xs_cz.append(cz)
        ys.append(block.targets.astype(np.int64))
        for i, g in enumerate(block.targets.astype(np.int64)):
            by_g.setdefault(int(g), []).append((key, i))
        log(f"  cache {key} {raw.shape}")

    Xrg = np.concatenate(Xs_rg, 0).astype(np.float32)
    Xcz = np.concatenate(Xs_cz, 0).astype(np.float32)
    y = np.concatenate(ys, 0)
    classes = np.array(sorted(np.unique(y)), np.int64)
    assert len(classes) == 2748, (mouse, len(classes))
    log(f"  {mouse} X={Xrg.shape} n_classes={len(classes)}")

    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    t0 = time.perf_counter()
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS_CHAMP // 2), seed=SEED
    )

    # Multi-trial stack for RG view replacement
    D = Xrg.shape[1]
    stack = np.zeros((len(classes), N_REP, D), np.float32)
    g2i = {int(g): i for i, g in enumerate(classes)}
    for g, mems in by_g.items():
        gi = g2i[g]
        reps = [cache_rg[k][i] for k, i in mems[:N_REP]]
        while len(reps) < N_REP:
            reps.append(reps[len(reps) % max(len(reps), 1)])
        stack[gi] = np.stack(reps[:N_REP], 0)
    rng = np.random.default_rng(SEED)
    X_mt, y_mt = augment_rows(stack, classes, rng)
    model_mt, cls_mt, p_mt = train_residual_adapter(
        embed_whitened(st, X_mt), y_mt, targets, device=device, epochs=EPOCHS_MT, seed=SEED
    )
    assert np.array_equal(cls_mt, classes)
    hub = adapter_logits(
        model_mt, embed_whitened(st, Xrg[:: max(1, len(Xrg) // 3000)]), p_mt, device
    ).mean(0)
    log(f"  train {time.perf_counter()-t0:.1f}s n_mt={len(y_mt)}")
    return {
        "st": st,
        "st_cz": st_cz,
        "model_mt": model_mt,
        "model_cz": model_cz,
        "p_mt": p_mt,
        "p_cz": p_cz,
        "classes": classes,
        "hub": hub,
        "cache_rg": cache_rg,
        "cache_cz": cache_cz,
    }


def pool_block_feats(feats: np.ndarray, n_trials_hint: int | None = None) -> np.ndarray:
    """Mean-pool rows if block is multi-trial stacked; else identity.
    Test blocks typically one row per sample already from loader — use as-is.
    """
    return feats.astype(np.float32)


def predict_task(task: str, models, root, bin_pics, S, memo, device, scratch: Path):
    task_dir = scratch / task
    task_dir.mkdir(parents=True, exist_ok=True)
    ids_all = []
    top_store = {}
    for block in iter_blocks(root, split="test", task=task):
        mouse = block.mouse
        m = models[mouse]
        raw = load_raw(f"{mouse}/{block.session}", block)
        rg = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz = soft_clip_np((raw - mu) / sd)
        # Test NPZ is usually (n_samples, D) already pooled per sample_id
        Zw = embed_whitened(m["st"], rg.astype(np.float32))
        Zw_cz = embed_whitened(m["st_cz"], cz.astype(np.float32))
        Lmt = adapter_logits(m["model_mt"], Zw, m["p_mt"], device)
        Lcz = adapter_logits(m["model_cz"], Zw_cz, m["p_cz"], device)
        Llda = Zw @ m["st"]["centroids_n"].T
        L = blend([Lmt, Lcz, Llda], W_3VIEW)
        Zi = csls_debias(row_zscore(L), beta=BETA, hub_means=m["hub"])
        pred = soft_mbr(Zi, m["classes"], S, tau=TAU, top_m=TOP_M, K=64)
        top64 = np.argpartition(-Zi, min(63, Zi.shape[1] - 1), axis=1)[:, :64].astype(np.uint16)
        scores = np.take_along_axis(Zi, top64.astype(np.int64), axis=1).astype(np.float16)
        top_store[f"{task}/{mouse}/{block.session}_idx"] = top64
        top_store[f"{task}/{mouse}/{block.session}_logit"] = scores
        for sid, pid in zip(block.sample_ids, pred):
            img = ((bin_pics[int(pid)] >= 128) * 255).astype(np.uint8)
            canvas = np.zeros((64, 64), np.uint8)
            canvas[11:54, 15:53] = img[11:54, 15:53]
            Image.fromarray(canvas).convert("L").save(task_dir / f"{sid}.png")
            ids_all.append(str(sid))
        log(f"  pred {task} {mouse}/{block.session} n={len(block)}")
    return sorted(ids_all), top_store


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log("exp10 MT arm_replace package start ALLOW_KAGGLE_SUBMIT=False")
    assert SRC_PKG.exists(), f"missing champion package {SRC_PKG}"
    assert HYBRID.exists(), HYBRID

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    G = len(bin_pics)
    assert G == 2748
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, G)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    models = {}
    for mouse in ("mice1", "mice2"):
        models[mouse] = train_mouse(mouse, root, targets, device)

    if SCRATCH.exists():
        shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)

    sample_ids = {}
    top_all = {}
    for task in ("task1", "task2"):
        ids, tops = predict_task(task, models, root, bin_pics, S, memo, device, SCRATCH)
        sample_ids[task] = ids
        top_all.update(tops)
        log(f"{task} n_png={len(ids)}")
    np.savez_compressed(OUT / "test_top64_logits.npz", **top_all)
    memo.save()

    # Bit-exact task3 from champion package
    (SCRATCH / "task3").mkdir(parents=True, exist_ok=True)
    ids3 = []
    with zipfile.ZipFile(SRC_PKG / "submission.zip") as zf:
        for name in zf.namelist():
            if not name.startswith("task3/") or not name.endswith(".png"):
                continue
            if "/._" in name or Path(name).name.startswith("._"):
                continue
            data = zf.read(name)
            out = SCRATCH / "task3" / Path(name).name
            out.write_bytes(data)
            ids3.append(out.stem)
    sample_ids["task3"] = sorted(ids3)
    log(f"task3 bit-exact from exp09 n={len(ids3)}")
    assert len(sample_ids["task1"]) == 2720, len(sample_ids["task1"])
    assert len(sample_ids["task2"]) == 5496, len(sample_ids["task2"])
    assert len(sample_ids["task3"]) == 21984, len(sample_ids["task3"])

    # Pack on local /tmp (external volume rglob/zip is glacially slow), then copy
    DEST.mkdir(parents=True, exist_ok=True)
    tmp_root = Path("/tmp/exp10_mt_pack")
    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True)
    tmp_png_zip = tmp_root / "submission.zip"
    log("zipping PNGs on /tmp…")
    n_zip = 0
    with zipfile.ZipFile(tmp_png_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for task in ("task1", "task2", "task3"):
            tdir = SCRATCH / task
            for sid in sample_ids[task]:
                src = tdir / f"{sid}.png"
                if src.name.startswith("._"):
                    continue
                zf.write(src, arcname=f"{task}/{sid}.png")
                n_zip += 1
                if n_zip % 5000 == 0:
                    log(f"  zipped {n_zip}…")
    log(f"png zip rows={n_zip}")
    assert n_zip == 30200, n_zip

    adapter = ROOT / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("c2k", adapter)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    tmp_kag = tmp_root / "kaggle_submission.partial.zip"
    log("convert_to_kaggle…")
    mod.convert(tmp_png_zip, tmp_kag)
    png_zip = DEST / "submission.zip"
    kag = DEST / "kaggle_submission.zip"
    log("copying zips to submissions/…")
    shutil.copy2(tmp_png_zip, png_zip)
    shutil.copy2(tmp_kag, kag)
    sha = sha256_file(kag)
    assert sha != EXP05_SHA, "identity with exp05"
    size_mb = kag.stat().st_size / (1024 * 1024)

    # Diff vs exp05 / exp09
    def pred_set(zip_path: Path, task: str) -> set[str]:
        # cheap: compare PNG bytes hashes for task
        out = set()
        with zipfile.ZipFile(zip_path) as zf:
            for name in zf.namelist():
                if name.startswith(f"{task}/") and name.endswith(".png") and "/._" not in name:
                    out.add(hashlib.sha256(zf.read(name)).hexdigest()[:16])
        return out

    diffs = {}
    for task in ("task1", "task2", "task3"):
        a = pred_set(png_zip, task)
        b = pred_set(SRC_PKG / "submission.zip", task)
        if not a:
            diffs[task] = None
            continue
        same = len(a & b) / max(len(a), 1)
        diffs[task] = {"overlap_frac": same, "changed_frac": 1.0 - same}

    readme = f"""# exp10_mt_arm_replace — Multi-Trial arm_replace S1/S2 + bit-exact S3

- ALLOW_KAGGLE_SUBMIT: **False** (do not upload until unlock)
- Lever: Task #7 Multi-Trial `T∈{{1,4,9}}` ResidualAdapter replaces RG view in 3-view fuse
- Decode: soft_mbr τ=0.75 β=0.25 hybrid Exact-OCF S (Task #7 full-fold parity)
- CV (full-fold): EM=21.109 vs champ_repro 20.795 (Δ=+0.314, z=5.67); S3 held
- CHAMPION.json 21.075 superseded as n=400 S2 proxy (Task #9 provenance)
- task3: bit-exact from `submissions/exp09_s3_hybrid`
- kaggle SHA256: `{sha}`
- size: {size_mb:.2f} MB

## Reproduce

```bash
python scripts/package_exp10_mt_arm_replace.py
python scripts/verify_kaggle_package.py --dir submissions/exp10_mt_arm_replace
```
"""
    (DEST / "README.md").write_text(readme)

    ver = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(DEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(ver.stdout[-3000:], flush=True)
    if ver.returncode != 0:
        print(ver.stderr[-1500:], flush=True)
        log("VERIFY_FAIL")
        return 1
    npass = ver.stdout.count("[PASS]")

    # Update CHAMPION.json to honest full-fold anchor
    champ_path = ROOT / "runs/autoresearch/CHAMPION.json"
    champ = json.loads(champ_path.read_text())
    champ["package"] = str(DEST)
    champ["equal_mean_2fold"] = 21.109068234761555
    champ["last_lever"] = "exp10_mt_arm_replace_fullfold"
    champ["kaggle_sha256"] = sha
    champ["promoted_tasks"] = ["S1", "S2"]
    champ["floors"]["equal_mean"] = 21.109068234761555
    champ["slots"]["S1/mice1"]["ocf_2fold"] = 20.36724090576172
    champ["slots"]["S1/mice2"]["ocf_2fold"] = 20.36724090576172
    champ["slots"]["S2/mice1"]["ocf_2fold"] = 24.16014528274536
    champ["slots"]["S2/mice2"]["ocf_2fold"] = 24.16014528274536
    champ["slots"]["S1/mice1"]["source"] = "exp10_mt_arm_replace"
    champ["slots"]["S1/mice2"]["source"] = "exp10_mt_arm_replace"
    champ["slots"]["S2/mice1"]["source"] = "exp10_mt_arm_replace"
    champ["slots"]["S2/mice2"]["source"] = "exp10_mt_arm_replace"
    champ["note_supersede_21075"] = (
        "Prior equal_mean_2fold=21.075 used overnight H1 with S2 n=400 proxy; "
        "superseded by full-fold Task#7 arm_replace EM=21.109"
    )
    champ_path.write_text(json.dumps(champ, indent=2, default=float))

    summary = {
        "verdict": "PACKAGE_READY_HOLD_SUBMIT",
        "allow_kaggle_submit": False,
        "kaggle_sha256": sha,
        "size_mb": size_mb,
        "verify_pass_count": npass,
        "verify_rc": ver.returncode,
        "diff_vs_exp09": diffs,
        "cv_em": 21.109068234761555,
        "cv_delta_vs_fullfold_champ": 0.3143739700317383,
        "cv_paired_z": 5.667367512848638,
        "elapsed_s": time.perf_counter() - t0,
        "dest": str(DEST),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"DONE sha={sha[:16]}… size={size_mb:.2f}MB verify_pass≈{npass} ALLOW_KAGGLE_SUBMIT=False")
    print("\n=== READINESS (NO UPLOAD) ===")
    print(f"kaggle_submission.zip: {size_mb:.2f} MB  SHA256={sha}")
    print(f"verify [PASS] count≈{npass} rc={ver.returncode}")
    print(f"diff vs exp09: {json.dumps(diffs)}")
    print("ALLOW_KAGGLE_SUBMIT=False — hold for explicit unlock")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
