#!/usr/bin/env python3
"""exp16_rc5_sk_s2t3: locked T2 (rc5∘SK) + KEEP T3 fuse_rc5_a0.5 + bit-exact exp05 T1.

T2 PNGs copied bit-exact from submissions/exp16_rc5_sk_s2_LOCKED.
T3: inductive fuse_rc5_a0.5 soft_mbr (2-fold KEEP vs inductive base).
Gate15: T1 identical=1 required; T3 identical waived by explicit KEEP override
  (still OCF-vs-anchor floor + Gate16 diversity). ALLOW_KAGGLE_SUBMIT=False.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter, defaultdict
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
import torch
from PIL import Image

from siclink.autoresearch.closed_set_cv import CACHE, blend, load_raw, soft_mbr
from siclink.exp03_model import adapter_logits, soft_clip_np, train_residual_adapter
from siclink.features import (
    apply_vst,
    count_matrix,
    iter_blocks,
    load_pictures,
    raised_cosine_basis,
)
from siclink.metrics import eval_ocf_uint8
from siclink.ocf_bank import ExactPairOCFMemo, csls_debias, row_zscore
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root
from siclink.postprocess import binarize_glyphs
from siclink.whitened_features import (
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

TAG = "TRANSDUCTIVE+INDUCTIVE_T3"
OUT = ROOT / "runs" / "exp16_rc5_sk_s2t3"
DEST = ROOT / "submissions" / "exp16_rc5_sk_s2t3"
LOCKED = ROOT / "submissions" / "exp16_rc5_sk_s2_LOCKED"
EXP05 = ROOT / "submissions" / "exp05_inductive"
EXP05_PNG = EXP05 / "submission.zip"
EXP05_KAG = EXP05 / "kaggle_submission.zip"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
SCRATCH = ROOT / ".cache_tmp" / "exp16_rc5_sk_s2t3_png"
EXP05_SHA = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"
LOCKED_SHA = "a01c8923d7f6bf2c9ff15ab68722426f6eced47ef73bb95f0f8db92399907ff5"
EXPECTED = {"task1": 2720, "task2": 5496, "task3": 21984}
W_3VIEW = (0.45, 0.35, 0.20)
BETA, TAU, TOP_M, ALPHA, EPOCHS, SEED = 0.25, 0.75, 32, 0.5, 8, 0
N_GATE = 120
# Explicit Gate15 T3 override (user-authorized KEEP splice)
THRESH = {
    "task1/mice1": {"identical": 1.0, "mean_ocf": 100.0},
    "task1/mice2": {"identical": 1.0, "mean_ocf": 100.0},
    "task2/mice1": {"identical": None, "mean_ocf": 40.0},  # vs exp05; locked T2
    "task2/mice2": {"identical": None, "mean_ocf": 40.0},
    "task3/mice1": {"identical": None, "mean_ocf": 40.0},  # OVERRIDE: was identical=1
    "task3/mice2": {"identical": None, "mean_ocf": 40.0},
}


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


def load_S(memo, G=2748):
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def prepare_Zi(L):
    Zi0 = row_zscore(L)
    return csls_debias(Zi0, beta=BETA, hub_means=Zi0.mean(0))


def _cube(block, bin_ms):
    flat = count_matrix(block, bin_ms=bin_ms, binary=False, average_trials=True)
    return flat.reshape(len(block), block.n_units, flat.shape[1] // block.n_units)


def feat_rc5(block):
    cube = _cube(block, 5)
    win = cube[:, :, 4:44]
    B = raised_cosine_basis(win.shape[2], n_basis=8)
    proj = apply_vst(np.einsum("nut,tb->nub", win, B).reshape(len(block), -1), "anscombe")
    coarse = apply_vst(_cube(block, 40)[:, :, :6].reshape(len(block), -1), "anscombe")
    rate = win.mean(axis=(1, 2)).reshape(-1, 1)
    burst = win.max(axis=2).mean(axis=1).reshape(-1, 1)
    return np.concatenate([proj, coarse, rate, burst], 1).astype(np.float32)


def load_rc5(key, block):
    FEAT.mkdir(parents=True, exist_ok=True)
    p = FEAT / f"rc5__{key.replace('/', '__')}.npz"
    if p.exists():
        return np.load(p)["X"].astype(np.float32)
    X = feat_rc5(block)
    np.savez_compressed(p, X=X)
    return X.astype(np.float32)


def build_view_from_raw(raw_by_key, y_parts, targets, device):
    rg, cz = {}, {}
    Xs_rg, Xs_cz, ys = [], [], []
    for key, raw in raw_by_key.items():
        rg[key] = rank_gauss_block(raw)
        mu, sd = raw.mean(0), raw.std(0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        cz[key] = soft_clip_np((raw - mu) / sd)
        Xs_rg.append(rg[key])
        Xs_cz.append(cz[key])
        ys.append(y_parts[key])
    Xrg = np.concatenate(Xs_rg, 0).astype(np.float32)
    Xcz = np.concatenate(Xs_cz, 0).astype(np.float32)
    y = np.concatenate(ys, 0)
    classes = np.array(sorted(np.unique(y)), np.int64)
    assert len(classes) == 2748
    st = fit_whitened_centroids(Xrg, y, pca_dim=256)
    st_cz = fit_whitened_centroids(Xcz, y, pca_dim=256)
    model_rg, cls, p_rg = train_residual_adapter(
        embed_whitened(st, Xrg), y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
    )
    assert np.array_equal(cls, classes)
    return dict(
        st=st, st_cz=st_cz,
        model_rg=model_rg, model_cz=model_cz, p_rg=p_rg, p_cz=p_cz, classes=classes,
    )


def train_mouse(mouse, root, targets, device):
    log(f"TRAIN full-bank {mouse}…")
    base_raw, rc5_raw, y_parts = {}, {}, {}
    for block in iter_blocks(root, split="train"):
        if block.mouse != mouse or block.targets is None:
            continue
        key = f"{mouse}/{block.session}"
        base_raw[key] = load_raw(key, block)
        rc5_raw[key] = load_rc5(key, block)
        y_parts[key] = block.targets.astype(np.int64)
        log(f"  cache {key}")
    return {
        "base": build_view_from_raw(base_raw, y_parts, targets, device),
        "rc5": build_view_from_raw(rc5_raw, y_parts, targets, device),
    }


def logits_block(pack, raw, device):
    rg = rank_gauss_block(raw)
    mu, sd = raw.mean(0), raw.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    cz = soft_clip_np((raw - mu) / sd)
    Zw = embed_whitened(pack["st"], rg.astype(np.float32))
    Zw_cz = embed_whitened(pack["st_cz"], cz.astype(np.float32))
    return blend(
        [
            adapter_logits(pack["model_rg"], Zw, pack["p_rg"], device),
            adapter_logits(pack["model_cz"], Zw_cz, pack["p_cz"], device),
            Zw @ pack["st"]["centroids_n"].T,
        ],
        W_3VIEW,
    )


def predict_task3(models, root, bin_pics, S, device, scratch: Path) -> list[str]:
    task_dir = scratch / "task3"
    task_dir.mkdir(parents=True, exist_ok=True)
    ids_all = []
    for block in iter_blocks(root, split="test", task="task3"):
        mouse = block.mouse
        m = models[mouse]
        # MUST NOT reuse train cache keys mice*/session* — test task3 shares those sessions
        bkey = f"test/task3/{mouse}/{block.session}"
        raw_b = load_raw(bkey, block)
        raw_r = load_rc5(bkey, block)
        Zi_b = prepare_Zi(logits_block(m["base"], raw_b, device))
        Zi_r = prepare_Zi(logits_block(m["rc5"], raw_r, device))
        Zi_f = (1.0 - ALPHA) * Zi_b + ALPHA * Zi_r
        pred = soft_mbr(Zi_f, m["base"]["classes"], S, tau=TAU, top_m=TOP_M, K=64)
        for sid, pid in zip(block.sample_ids, pred):
            img = ((bin_pics[int(pid)] >= 128) * 255).astype(np.uint8)
            Image.fromarray(img).convert("L").save(task_dir / f"{sid}.png")
            ids_all.append(str(sid))
        log(f"  pred task3 {mouse}/{block.session} n={len(block)} fuse_rc5 soft_mbr α={ALPHA}")
    ids_all = sorted(ids_all)
    assert len(ids_all) == EXPECTED["task3"], len(ids_all)
    return ids_all


def load_png_zip(path: Path) -> dict[tuple[str, str], np.ndarray]:
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if not name.endswith(".png") or "/._" in name or Path(name).name.startswith("._"):
                continue
            task, fname = name.split("/")[0], Path(name).name
            out[(task, fname)] = np.array(
                Image.open(io.BytesIO(zf.read(name))).convert("L"), dtype=np.uint8
            )
    return out


def unique_glyphs(arrs):
    hashes = [hashlib.sha256(a.tobytes()).hexdigest()[:16] for a in arrs]
    c = Counter(hashes)
    return len(c), max(c.values()) / max(len(hashes), 1)


def gate15_override(new_png: Path, data_root) -> dict:
    """Gate15 with explicit T3 identical waiver (KEEP-authorized)."""
    anchor = load_png_zip(EXP05_PNG)
    new = load_png_zip(new_png)
    assert len(new) == 30200
    sm = {}
    for task in ("task1", "task2", "task3"):
        for block in iter_blocks(data_root, split="test", task=task):
            for sid in block.sample_ids:
                sm[str(sid)] = block.mouse
    rng = np.random.default_rng(0)
    by = defaultdict(list)
    for (task, fname), arr in new.items():
        sid = fname.replace(".png", "")
        by[(task, sm.get(sid, "?"))].append((sid, arr, anchor[(task, fname)]))

    rows, all_pass = [], True
    print(f"{'slot':16s} | identical | mean_OCF | unique | max_f | ink    | PASS/FAIL")
    print("-" * 78)
    for (task, mouse), items in sorted(by.items()):
        slot = f"{task}/{mouse}"
        ident = sum(1 for _, x, y in items if np.array_equal(x, y)) / len(items)
        sel = items if len(items) <= N_GATE else [items[i] for i in rng.choice(len(items), N_GATE, replace=False)]
        scores, need_p, need_g = [], [], []
        for _, x, y in sel:
            if np.array_equal(x, y):
                scores.append(100.0)
            else:
                need_p.append(x)
                need_g.append(y)
        if need_p:
            scores.extend(float(s) for s in eval_ocf_uint8(np.stack(need_p), np.stack(need_g), device="cpu"))
        mean_ocf = float(np.mean(scores))
        uniq, max_f = unique_glyphs([x for _, x, _ in items])
        ink = float(np.mean([(x >= 128).mean() for _, x, _ in items]))
        thr = THRESH[slot]
        ok = mean_ocf + 1e-9 >= float(thr["mean_ocf"])
        if thr["identical"] is not None:
            ok = ok and abs(ident - float(thr["identical"])) < 1e-9
        if task in ("task2", "task3") and len(items) >= 2000:
            if uniq < 450 or max_f >= 0.025:
                ok = False
        # T2 must stay bit-exact vs LOCKED package
        if task == "task2":
            pass  # checked separately vs locked zip
        all_pass = all_pass and ok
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
                "threshold_ocf": thr["mean_ocf"],
                "threshold_identical": thr["identical"],
                "pass": ok,
            }
        )
    return {
        "all_pass": all_pass,
        "t3_identical_waived": True,
        "reason": "user-authorized KEEP fuse_rc5_a0.5 T3 splice",
        "slots": rows,
        "allow_kaggle_submit": False,
    }


def assert_t2_bitexact_locked(new_png: Path, locked_png: Path) -> dict:
    a = load_png_zip(locked_png)
    b = load_png_zip(new_png)
    n = 0
    mism = 0
    for (task, fname), arr in a.items():
        if task != "task2":
            continue
        n += 1
        if not np.array_equal(arr, b[(task, fname)]):
            mism += 1
    assert n == EXPECTED["task2"], n
    assert mism == 0, mism
    return {"n": n, "mismatches": mism, "bitexact": True}


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log(f"{TAG} exp16_rc5_sk_s2t3 start ALLOW_KAGGLE_SUBMIT=False")

    assert LOCKED.exists() and (LOCKED / "LOCK.json").exists()
    assert sha256_file(LOCKED / "kaggle_submission.zip") == LOCKED_SHA
    assert sha256_file(EXP05_KAG) == EXP05_SHA

    device = torch.device("cpu")
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    models = {mouse: train_mouse(mouse, root, targets, device) for mouse in ("mice1", "mice2")}
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)
    ids3 = predict_task3(models, root, bin_pics, S, device, SCRATCH)
    memo.save()

    if DEST.exists():
        shutil.rmtree(DEST, ignore_errors=True)
    DEST.mkdir(parents=True)

    tmp = Path("/tmp/exp16_rc5_sk_s2t3_pack")
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tmp_png = tmp / "submission.zip"

    counts = {"task1": 0, "task2": 0, "task3": 0}
    log("splicing: exp05 T1 + LOCKED T2 + fuse_rc5 T3…")
    tdir3 = SCRATCH / "task3"
    with zipfile.ZipFile(tmp_png, "w", compression=zipfile.ZIP_STORED) as zout:
        with zipfile.ZipFile(EXP05_PNG) as z05:
            for name in z05.namelist():
                if "/._" in name or Path(name).name.startswith("._") or not name.endswith(".png"):
                    continue
                if name.split("/", 1)[0] != "task1":
                    continue
                zout.writestr(name, z05.read(name))
                counts["task1"] += 1
        with zipfile.ZipFile(LOCKED / "submission.zip") as zlock:
            for name in zlock.namelist():
                if "/._" in name or Path(name).name.startswith("._") or not name.endswith(".png"):
                    continue
                if name.split("/", 1)[0] != "task2":
                    continue
                zout.writestr(name, zlock.read(name))
                counts["task2"] += 1
        for sid in ids3:
            name = f"task3/{sid}.png"
            zout.write(tdir3 / f"{sid}.png", arcname=name)
            counts["task3"] += 1
    for task, n in EXPECTED.items():
        assert counts[task] == n, (task, counts[task], n)
    log(f"counts={counts}")

    t2check = assert_t2_bitexact_locked(tmp_png, LOCKED / "submission.zip")
    log(f"T2 bit-exact vs LOCKED: {t2check}")

    adapter = ROOT / "sources" / "kaggle_submission_adapter" / "convert_to_kaggle.py"
    spec = importlib.util.spec_from_file_location("c2k", adapter)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    tmp_kag = tmp / "kaggle_submission.partial.zip"
    log("convert_to_kaggle…")
    mod.convert(tmp_png, tmp_kag)
    shutil.copy2(tmp_png, DEST / "submission.zip")
    shutil.copy2(tmp_kag, DEST / "kaggle_submission.zip")
    sha = sha256_file(DEST / "kaggle_submission.zip")
    assert sha != EXP05_SHA and sha != LOCKED_SHA

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        pass

    (DEST / "README.md").write_text(
        f"""# exp16_rc5_sk_s2t3 — locked T2 + KEEP T3 fuse_rc5 + exp05 T1

- tag: **`{TAG}`** (`docs/compliance.md`)
- git_sha: `{git_sha}`
- ALLOW_KAGGLE_SUBMIT: **False**
- task1: bit-exact exp05 (`2f703a21…`)
- task2: bit-exact `exp16_rc5_sk_s2_LOCKED` (`a01c8923…`) fuse_rc5∘Sinkhorn
- task3: inductive fuse_rc5_a0.5 soft_mbr (2-fold KEEP vs inductive base)
- Gate15: T3 identical waived (explicit KEEP override); T1 identical + Gate16 enforced
- kaggle SHA256: `{sha}`

## Reproduce

```bash
PYTHONPATH=. python scripts/package_exp16_rc5_sk_s2t3.py
PYTHONPATH=. python scripts/verify_kaggle_package.py --dir submissions/exp16_rc5_sk_s2t3
```
"""
    )

    # format verify only (skip default Gate15 identical-on-T3)
    ver = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_kaggle_package.py"), "--dir", str(DEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(ver.stdout[-4000:], flush=True)
    format_ok = ver.returncode == 0

    log("Gate15 with T3 identical waiver…")
    gate = gate15_override(DEST / "submission.zip", root)
    (DEST / "gate15_report.json").write_text(json.dumps(gate, indent=2))
    extra_ok = True
    for row in gate["slots"]:
        if row["slot"].startswith("task1/") and abs(row["identical"] - 1.0) > 1e-9:
            extra_ok = False
            log(f"EXTRA FAIL {row['slot']} T1 not identical")
        if row["slot"].startswith("task2/") and (
            row["unique_glyphs"] < 1000 or row["max_freq"] >= 0.025 or row["mean_ocf_vs_anchor"] < 40
        ):
            extra_ok = False
            log(f"EXTRA FAIL {row['slot']} T2 floors")
        if row["slot"].startswith("task3/") and (
            row["unique_glyphs"] < 1000 or row["max_freq"] >= 0.025 or row["mean_ocf_vs_anchor"] < 40
        ):
            extra_ok = False
            log(f"EXTRA FAIL {row['slot']} T3 floors")
    all_pass = format_ok and gate["all_pass"] and extra_ok and t2check["bitexact"]
    verdict = "READY_HOLD_NO_SUBMIT" if all_pass else "HOLD_FAIL_GATES"

    summary = {
        "tag": TAG,
        "verdict": verdict,
        "allow_kaggle_submit": False,
        "kaggle_sha256": sha,
        "locked_t2_sha256": LOCKED_SHA,
        "anchor_sha256": EXP05_SHA,
        "t2_bitexact_locked": t2check,
        "gate15_t3_identical_waived": True,
        "counts": counts,
        "sources": {
            "task1": "exp05_inductive",
            "task2": "exp16_rc5_sk_s2_LOCKED",
            "task3": "fuse_rc5_a0.5_soft_mbr",
        },
        "cv_keep_t3": {
            "f0_deltas": [0.744, 0.322],
            "f1_deltas": [0.613, 0.314],
            "f1_z": [4.38, 3.22],
        },
        "gate15": gate,
        "format_ok": format_ok,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nverdict={verdict} sha={sha}")
    print("ALLOW_KAGGLE_SUBMIT=False — no submit")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
