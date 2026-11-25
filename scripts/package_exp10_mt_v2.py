#!/usr/bin/env python3
"""exp10_mt_v2: MT arm_replace S1/S2 + bit-exact exp05 S3 + CSLS hub parity.

Fixes vs broken exp10_mt_arm_replace (LB 16.16):
  1) task3 bit-exact from submissions/exp05_inductive (NEVER exp09)
  2) prepare_Zi uses hub_means=Zi0.mean(0) like Task #7 CV
  3) Fold-0 prepare_Zi / soft_mbr parity assertion (<1e-5)

ALLOW_KAGGLE_SUBMIT=False — build zip only, do NOT upload.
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
    explode,
    load_raw,
    pick_device,
    pool,
    soft_mbr,
)
from siclink.exp03_model import (  # noqa: E402
    adapter_logits,
    soft_clip_np,
    train_residual_adapter,
)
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

OUT = ROOT / "runs" / "exp10_mt_v2"
DEST = ROOT / "submissions" / "exp10_mt_v2"
ANCHOR = ROOT / "submissions" / "exp05_inductive"
ANCHOR_PNG = ANCHOR / "submission.zip"
ANCHOR_KAG = ANCHOR / "kaggle_submission.zip"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
SCRATCH = ROOT / ".cache_tmp" / "exp10_mt_v2_png"
TAU, BETA, TOP_M = 0.75, 0.25, 32
W_3VIEW = (0.45, 0.35, 0.20)
N_REP, N_K4, N_K9 = 16, 3, 2
EPOCHS_CHAMP, EPOCHS_MT, SEED = 8, 6, 0
EXP05_SHA = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"
BANNED_EXP09 = ROOT / "submissions" / "exp09_s3_hybrid"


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
    """Task #7 CV parity: CSLS hub = column means of row-zscored fused logits."""
    Zi0 = row_zscore(logits)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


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


def assert_prepare_zi_parity(device, root, bin_pics, S, memo, targets) -> dict:
    """Unit test: prepare_Zi matches Task #7 formula on Fold-0 S1/S2 fused logits."""
    log("PARITY: Fold-0 prepare_Zi vs Task#7 formula…")
    # Synthetic exact match
    rng = np.random.default_rng(0)
    Lsyn = rng.standard_normal((128, 512)).astype(np.float32)
    Zi0 = row_zscore(Lsyn)
    ref = csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))
    got = prepare_Zi(Lsyn)
    syn_max = float(np.max(np.abs(got - ref)))
    assert syn_max < 1e-5, syn_max

    # Fold-0 mice1 S1/S2: build L_replace like Task #7, compare Zi + preds
    proto = build_fold_protocol(root, fold=0)
    mouse = "mice1"
    fit = [it for it in proto["train_fit"] if it["mouse"] == mouse]
    rg, cz = {}, {}
    for key, block in proto["blocks"].items():
        if not key.startswith(mouse + "/"):
            continue
        raw = load_raw(key, block)
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
    Xrg, y, _ = explode(rg, fit)
    Xcz, _, _ = explode(cz, fit)
    classes = np.array(sorted(np.unique(y)), np.int64)
    assert len(classes) == 2408, len(classes)

    by_g: dict[int, list] = {}
    for it in fit:
        for m in it["members"]:
            by_g.setdefault(int(it["target"]), []).append(m)
    D = next(iter(rg.values())).shape[1]
    # Task #7 used N_REP=9 for fold CV; keep that for parity train path
    n_rep_cv = 9
    stack = np.zeros((len(classes), n_rep_cv, D), np.float32)
    g2i = {int(g): i for i, g in enumerate(classes)}
    for g, mems in by_g.items():
        gi = g2i[g]
        reps = [rg[m.block_key][m.sample_index] for m in mems[:n_rep_cv]]
        while len(reps) < n_rep_cv:
            reps.append(reps[len(reps) % max(len(reps), 1)])
        stack[gi] = np.stack(reps[:n_rep_cv], 0)

    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS_CHAMP // 2), seed=SEED
    )
    rng2 = np.random.default_rng(SEED)
    X_mt, y_mt = augment_rows(stack, classes, rng2)
    model_mt, cls_mt, p_mt = train_residual_adapter(
        embed_whitened(st, X_mt), y_mt, targets, device=device, epochs=EPOCHS_MT, seed=SEED
    )
    assert np.array_equal(cls_mt, classes)

    max_diffs = {}
    pred_ok = {}
    for task, key in (("S1", "val_s1"), ("S2", "val_s2")):
        items = [it for it in proto[key] if it["mouse"] == mouse]
        Xr = np.stack([pool(rg, it, huber=True) for it in items]).astype(np.float32)
        Xc = np.stack([pool(cz, it, huber=True) for it in items]).astype(np.float32)
        Zq = embed_whitened(st, Xr)
        Zqc = embed_whitened(st_cz, Xc)
        Lmt = adapter_logits(model_mt, Zq, p_mt, device)
        Lcz = adapter_logits(model_cz, Zqc, p_cz, device)
        Llda = Zq @ st["centroids_n"].T
        L_replace = blend([Lmt, Lcz, Llda], W_3VIEW)

        Zi_pkg = prepare_Zi(L_replace)
        Zi0 = row_zscore(L_replace)
        Zi_t7 = csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))
        md = float(np.max(np.abs(Zi_pkg - Zi_t7)))
        assert md < 1e-5, (task, md)
        pred_pkg = soft_mbr(Zi_pkg, classes, S, tau=TAU, top_m=TOP_M, K=64)
        pred_t7 = soft_mbr(Zi_t7, classes, S, tau=TAU, top_m=TOP_M, K=64)
        assert np.array_equal(pred_pkg, pred_t7), task
        max_diffs[task] = md
        pred_ok[task] = True
        log(f"  Fold-0 mice1/{task}: prepare_Zi max_abs={md:.2e} pred_equal=True")

    out = {
        "synthetic_max_abs": syn_max,
        "fold0_mice1_max_abs": max_diffs,
        "fold0_mice1_pred_equal": pred_ok,
        "pass": True,
        "threshold": 1e-5,
    }
    (OUT / "parity_assert.json").write_text(json.dumps(out, indent=2))
    log(f"PARITY PASS synthetic={syn_max:.2e} fold0={max_diffs}")
    return out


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
    log(f"  train {time.perf_counter()-t0:.1f}s n_mt={len(y_mt)}")
    return {
        "st": st,
        "st_cz": st_cz,
        "model_mt": model_mt,
        "model_cz": model_cz,
        "p_mt": p_mt,
        "p_cz": p_cz,
        "classes": classes,
        "cache_rg": cache_rg,
        "cache_cz": cache_cz,
    }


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
        Zw = embed_whitened(m["st"], rg.astype(np.float32))
        Zw_cz = embed_whitened(m["st_cz"], cz.astype(np.float32))
        Lmt = adapter_logits(m["model_mt"], Zw, m["p_mt"], device)
        Lcz = adapter_logits(m["model_cz"], Zw_cz, m["p_cz"], device)
        Llda = Zw @ m["st"]["centroids_n"].T
        L = blend([Lmt, Lcz, Llda], W_3VIEW)
        # CSLS hub parity with Task #7 (NOT train-MT hub)
        Zi = prepare_Zi(L)
        pred = soft_mbr(Zi, m["classes"], S, tau=TAU, top_m=TOP_M, K=64)
        top64 = np.argpartition(-Zi, min(63, Zi.shape[1] - 1), axis=1)[:, :64].astype(np.uint16)
        scores = np.take_along_axis(Zi, top64.astype(np.int64), axis=1).astype(np.float16)
        top_store[f"{task}/{mouse}/{block.session}_idx"] = top64
        top_store[f"{task}/{mouse}/{block.session}_logit"] = scores
        for sid, pid in zip(block.sample_ids, pred):
            img = ((bin_pics[int(pid)] >= 128) * 255).astype(np.uint8)
            # Keep ink like exp05 (no forced border zero) for Gate15 proximity
            Image.fromarray(img).convert("L").save(task_dir / f"{sid}.png")
            ids_all.append(str(sid))
        log(f"  pred {task} {mouse}/{block.session} n={len(block)}")
    return sorted(ids_all), top_store


def copy_task3_from_exp05(scratch: Path, sid_mouse: dict[str, str]) -> list[str]:
    """Bit-exact task3 from exp05; assert 100% identical per mouse."""
    assert ANCHOR_PNG.exists(), ANCHOR_PNG
    assert sha256_file(ANCHOR_KAG) == EXP05_SHA, "anchor kaggle SHA mismatch"
    assert sha256_file(ANCHOR_KAG).startswith("2f703a21")
    # Permanent ban: never read exp09 for S3
    assert "exp09" not in str(ANCHOR).lower()
    assert BANNED_EXP09 != ANCHOR

    tdir = scratch / "task3"
    tdir.mkdir(parents=True, exist_ok=True)
    ids3: list[str] = []
    with zipfile.ZipFile(ANCHOR_PNG) as zf:
        for name in zf.namelist():
            if not name.startswith("task3/") or not name.endswith(".png"):
                continue
            if "/._" in name or Path(name).name.startswith("._"):
                continue
            data = zf.read(name)
            out = tdir / Path(name).name
            out.write_bytes(data)
            ids3.append(out.stem)
    ids3 = sorted(ids3)
    assert len(ids3) == 21984, len(ids3)

    # 100% byte-identical per mouse vs anchor
    with zipfile.ZipFile(ANCHOR_PNG) as zf:
        for mouse in ("mice1", "mice2"):
            n = same = 0
            for sid in ids3:
                if sid_mouse.get(sid) != mouse:
                    continue
                n += 1
                a = zf.read(f"task3/{sid}.png")
                b = (tdir / f"{sid}.png").read_bytes()
                same += int(a == b)
            frac = same / max(n, 1)
            log(f"  task3/{mouse} bit-exact {same}/{n} = {frac:.6f}")
            assert frac == 1.0, (mouse, frac, n)
            assert n > 0
    log(f"task3 bit-exact from exp05 n={len(ids3)} (exp09 banned)")
    return ids3


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log("exp10_mt_v2 start ALLOW_KAGGLE_SUBMIT=False")
    assert HYBRID.exists(), HYBRID
    assert ANCHOR_PNG.exists(), ANCHOR_PNG
    assert sha256_file(ANCHOR_KAG) == EXP05_SHA

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    G = len(bin_pics)
    assert G == 2748
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo, G)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    # Sid → mouse for task3 identity asserts
    sid_mouse: dict[str, str] = {}
    for task in ("task1", "task2", "task3"):
        for block in iter_blocks(root, split="test", task=task):
            for sid in block.sample_ids:
                sid_mouse[str(sid)] = block.mouse

    parity = assert_prepare_zi_parity(device, root, bin_pics, S, memo, targets)

    models = {}
    for mouse in ("mice1", "mice2"):
        models[mouse] = train_mouse(mouse, root, targets, device)

    if SCRATCH.exists():
        shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)

    sample_ids: dict[str, list[str]] = {}
    top_all = {}
    for task in ("task1", "task2"):
        ids, tops = predict_task(task, models, root, bin_pics, S, memo, device, SCRATCH)
        sample_ids[task] = ids
        top_all.update(tops)
        log(f"{task} n_png={len(ids)}")
    np.savez_compressed(OUT / "test_top64_logits.npz", **top_all)
    memo.save()

    sample_ids["task3"] = copy_task3_from_exp05(SCRATCH, sid_mouse)
    assert len(sample_ids["task1"]) == 2720
    assert len(sample_ids["task2"]) == 5496
    assert len(sample_ids["task3"]) == 21984

    DEST.mkdir(parents=True, exist_ok=True)
    tmp_root = Path("/tmp/exp10_mt_v2_pack")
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
                zf.write(src, arcname=f"{task}/{sid}.png")
                n_zip += 1
                if n_zip % 5000 == 0:
                    log(f"  zipped {n_zip}…")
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
    shutil.copy2(tmp_png_zip, png_zip)
    shutil.copy2(tmp_kag, kag)
    sha = sha256_file(kag)
    assert sha != EXP05_SHA, "identity with exp05 (S1/S2 must change)"
    assert sha.startswith("2f703a21") is False
    size_mb = kag.stat().st_size / (1024 * 1024)

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        pass

    readme = f"""# exp10_mt_v2 — MT arm_replace S1/S2 + bit-exact exp05 S3

- git_sha: `{git_sha}`
- ALLOW_KAGGLE_SUBMIT: **False**
- Fixes: exp05 S3 passthrough (exp09 banned); prepare_Zi hub=Zi0.mean(0); Gate15 mandatory
- Decode: soft_mbr τ=0.75 β=0.25 hybrid Exact-OCF S; w=0.45/0.35/0.20
- kaggle SHA256: `{sha}`
- size: {size_mb:.2f} MB
- parity: {json.dumps(parity)}

## Reproduce

```bash
PYTHONPATH=. python scripts/package_exp10_mt_v2.py
PYTHONPATH=. python scripts/verify_kaggle_package.py --dir submissions/exp10_mt_v2
PYTHONPATH=. python scripts/verify_gate15_anchor.py --dir submissions/exp10_mt_v2
```
"""
    (DEST / "README.md").write_text(readme)

    ver = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(DEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(ver.stdout[-2500:], flush=True)
    npass = ver.stdout.count("[PASS]")
    if ver.returncode != 0:
        print(ver.stderr[-1500:], flush=True)
        log("VERIFY_14_FAIL")
        return 1

    gate = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_gate15_anchor.py"), "--dir", str(DEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(gate.stdout[-4000:], flush=True)
    if gate.returncode != 0:
        print(gate.stderr[-1500:], flush=True)

    gate_json_path = DEST / "gate15_report.json"
    gate_rep = json.loads(gate_json_path.read_text()) if gate_json_path.exists() else {}
    all_pass = bool(gate_rep.get("all_pass")) and npass >= 14 and ver.returncode == 0
    verdict = "READY_FOR_NEXT_UTC_SUBMIT" if all_pass else "FALLBACK_TO_EXP10_RECOVERED"

    summary = {
        "verdict": verdict,
        "allow_kaggle_submit": False,
        "kaggle_sha256": sha,
        "size_mb": size_mb,
        "verify_14_pass": npass,
        "parity": parity,
        "gate15": gate_rep,
        "s3_source": "submissions/exp05_inductive",
        "exp09_banned": True,
        "elapsed_s": time.perf_counter() - t0,
        "dest": str(DEST),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log(f"DONE verdict={verdict} sha={sha[:16]}… ALLOW_KAGGLE_SUBMIT=False")
    print("\n=== PACKAGE VERDICT (NO UPLOAD) ===")
    print(f"verdict={verdict}")
    print(f"parity={json.dumps(parity)}")
    print("ALLOW_KAGGLE_SUBMIT=False")
    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
