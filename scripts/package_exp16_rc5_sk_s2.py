#!/usr/bin/env python3
"""exp16_rc5_sk_s2: fuse_rc5_a0.5 ∘ Sinkhorn τ=0.5 on task2 + bit-exact exp05 T1/T3.

2-fold KEEP vs sinkhorn_only (F0 Δ=+2.52/+1.48; F1 Δ=+0.94/+0.99; z≥2.5).
Tag: TRANSDUCTIVE. ALLOW_KAGGLE_SUBMIT=False — package + Gate15 only, no upload.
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

TAG = "TRANSDUCTIVE"
OUT = ROOT / "runs" / "exp16_rc5_sk_s2"
DEST = ROOT / "submissions" / "exp16_rc5_sk_s2"
ANCHOR = ROOT / "submissions" / "exp05_inductive"
ANCHOR_PNG = ANCHOR / "submission.zip"
ANCHOR_KAG = ANCHOR / "kaggle_submission.zip"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
FEAT = ROOT / ".cache_tmp" / "exp16_temporal_feats"
SCRATCH = ROOT / ".cache_tmp" / "exp16_rc5_sk_s2_png"
EXP05_SHA = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"
EXPECTED = {"task1": 2720, "task2": 5496, "task3": 21984}

W_3VIEW = (0.45, 0.35, 0.20)
BETA, TOP_M, TAU_SK, N_SK, ALPHA, EPOCHS, SEED = 0.25, 32, 0.5, 20, 0.5, 8, 0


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


def sinkhorn_knopp(L, tau=TAU_SK, n_iters=N_SK):
    log_p = L / max(tau, 1e-6)
    log_p = log_p - log_p.max(axis=1, keepdims=True)
    P = np.exp(log_p)
    P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    for _ in range(n_iters):
        P = P / P.sum(axis=0, keepdims=True).clip(1e-12)
        P = P / P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


def sinkhorn_mbr(Zi, classes, S):
    """Match KEEP diagnostic: Sinkhorn posterior × hybrid OCF MBR."""
    P = sinkhorn_knopp(Zi)
    classes = np.asarray(classes, np.int64)
    N = len(Zi)
    top = np.argpartition(-Zi, min(TOP_M, Zi.shape[1] - 1), axis=1)[:, :TOP_M]
    cand = np.argpartition(-Zi, min(64, Zi.shape[1] - 1), axis=1)[:, :64]
    pred = np.empty(N, np.int64)
    rows = np.arange(N)[:, None]
    post = P[rows, top]
    post = post / post.sum(1, keepdims=True).clip(1e-8)
    for i in range(N):
        t_ids, c_ids = classes[top[i]], classes[cand[i]]
        exp_s = S[np.ix_(c_ids, t_ids)] @ post[i]
        pred[i] = int(c_ids[int(np.argmax(exp_s))])
    return pred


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
    Zw = embed_whitened(st, Xrg)
    model_rg, cls, p_rg = train_residual_adapter(
        Zw, y, targets, device=device, epochs=EPOCHS, seed=SEED
    )
    model_cz, _, p_cz = train_residual_adapter(
        embed_whitened(st_cz, Xcz), y, targets, device=device, epochs=max(6, EPOCHS // 2), seed=SEED
    )
    assert np.array_equal(cls, classes)
    return dict(
        rg=rg, cz=cz, st=st, st_cz=st_cz,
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
        log(f"  cache {key} {base_raw[key].shape}")
    pb = build_view_from_raw(base_raw, y_parts, targets, device)
    pr = build_view_from_raw(rc5_raw, y_parts, targets, device)
    return {"base": pb, "rc5": pr, "classes": pb["classes"]}


def logits_block(pack, raw, device):
    rg = rank_gauss_block(raw)
    mu, sd = raw.mean(0), raw.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    cz = soft_clip_np((raw - mu) / sd)
    # Use train session stats? For test session5, block-local z is what CV used via soft_clip on raw
    # But pack stores train rg/cz — for query we recompute block-local like package_exp10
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


def predict_task2(models, root, bin_pics, S, device, scratch: Path) -> list[str]:
    task_dir = scratch / "task2"
    task_dir.mkdir(parents=True, exist_ok=True)
    ids_all = []
    for block in iter_blocks(root, split="test", task="task2"):
        mouse = block.mouse
        assert block.session == "session5"
        m = models[mouse]
        key = f"{mouse}/{block.session}"
        raw_b = load_raw(key, block)
        raw_r = load_rc5(key, block)
        Zi_b = prepare_Zi(logits_block(m["base"], raw_b, device))
        Zi_r = prepare_Zi(logits_block(m["rc5"], raw_r, device))
        Zi_f = (1.0 - ALPHA) * Zi_b + ALPHA * Zi_r
        assert Zi_f.shape == (len(block), 2748), Zi_f.shape
        pred = sinkhorn_mbr(Zi_f, m["classes"], S)
        for sid, pid in zip(block.sample_ids, pred):
            img = ((bin_pics[int(pid)] >= 128) * 255).astype(np.uint8)
            Image.fromarray(img).convert("L").save(task_dir / f"{sid}.png")
            ids_all.append(str(sid))
        log(f"  pred task2 {mouse} n={len(block)} fuse_rc5∘sinkhorn α={ALPHA} τ={TAU_SK}")
    ids_all = sorted(ids_all)
    assert len(ids_all) == EXPECTED["task2"]
    return ids_all


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log(f"{TAG} exp16_rc5_sk_s2 start ALLOW_KAGGLE_SUBMIT=False")

    assert ANCHOR_PNG.exists() and ANCHOR_KAG.exists() and HYBRID.exists()
    sha_anchor = sha256_file(ANCHOR_KAG)
    assert sha_anchor == EXP05_SHA, sha_anchor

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
    ids2 = predict_task2(models, root, bin_pics, S, device, SCRATCH)
    memo.save()

    if DEST.exists():
        shutil.rmtree(DEST, ignore_errors=True)
    DEST.mkdir(parents=True)

    tmp = Path("/tmp/exp16_rc5_sk_s2_pack")
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tmp_png = tmp / "submission.zip"

    counts = {"task1": 0, "task2": 0, "task3": 0}
    log("splicing zip: exp05 task1/task3 + rc5∘sinkhorn task2…")
    tdir2 = SCRATCH / "task2"
    with zipfile.ZipFile(tmp_png, "w", compression=zipfile.ZIP_STORED) as zout:
        with zipfile.ZipFile(ANCHOR_PNG) as z05:
            for name in z05.namelist():
                if "/._" in name or Path(name).name.startswith("._"):
                    continue
                if not name.endswith(".png"):
                    continue
                task = name.split("/", 1)[0]
                if task not in ("task1", "task3"):
                    continue
                zout.writestr(name, z05.read(name))
                counts[task] += 1
        for sid in ids2:
            name = f"task2/{sid}.png"
            zout.write(tdir2 / f"{sid}.png", arcname=name)
            counts["task2"] += 1
    for task, n in EXPECTED.items():
        assert counts[task] == n, (task, counts[task], n)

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
    assert sha != EXP05_SHA

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        pass

    (DEST / "README.md").write_text(
        f"""# exp16_rc5_sk_s2 — {TAG} fuse_rc5∘Sinkhorn task2 + bit-exact exp05 S1/S3

- tag: **`{TAG}`** (`docs/compliance.md`)
- git_sha: `{git_sha}`
- ALLOW_KAGGLE_SUBMIT: **False**
- task1/task3: bit-exact `exp05_inductive` (`2f703a21…`)
- task2: multiscale_v2 ⊕ rc5 (α={ALPHA}) → prepare_Zi → Sinkhorn τ={TAU_SK} → hybrid OCF MBR
- 2-fold KEEP vs sinkhorn_only: F0 +2.52/+1.48; F1 +0.94/+0.99; z≥2.5
- kaggle SHA256: `{sha}`

## Reproduce

```bash
PYTHONPATH=. python scripts/package_exp16_rc5_sk_s2.py
PYTHONPATH=. python scripts/verify_submission.py --dir submissions/exp16_rc5_sk_s2
```
"""
    )

    ver = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_submission.py"), "--dir", str(DEST)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    print(ver.stdout[-6000:], flush=True)
    if ver.stderr:
        print(ver.stderr[-1500:], flush=True)

    gate_path = DEST / "gate15_report.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {}
    all_pass = ver.returncode == 0 and bool(gate.get("all_pass"))
    extra_ok = True
    for row in gate.get("slots", []):
        slot = row["slot"]
        if slot.startswith("task1/") or slot.startswith("task3/"):
            if abs(float(row["identical"]) - 1.0) > 1e-9 or float(row["mean_ocf_vs_anchor"]) < 99.99:
                extra_ok = False
                log(f"EXTRA FAIL {slot}")
        if slot.startswith("task2/"):
            if int(row["unique_glyphs"]) < 1000 or float(row["max_freq"]) >= 0.025:
                extra_ok = False
                log(f"EXTRA FAIL {slot} uniq/max_f")
            if float(row["mean_ocf_vs_anchor"]) < 40.0:
                extra_ok = False
                log(f"EXTRA FAIL {slot} OCF floor")
    all_pass = all_pass and extra_ok
    verdict = "READY_HOLD_NO_SUBMIT" if all_pass else "HOLD_FAIL_GATES"

    summary = {
        "tag": TAG,
        "verdict": verdict,
        "allow_kaggle_submit": False,
        "kaggle_sha256": sha,
        "anchor_sha256": EXP05_SHA,
        "alpha": ALPHA,
        "tau_sk": TAU_SK,
        "counts": counts,
        "sources": {
            "task1": "exp05_inductive",
            "task2": "fuse_rc5_a0.5+sinkhorn_tau0.5",
            "task3": "exp05_inductive",
        },
        "cv_keep": {
            "comparator": "sinkhorn_only",
            "f0_deltas": [2.515, 1.475],
            "f1_deltas": [0.942, 0.987],
            "f1_z": [3.02, 2.82],
        },
        "gate15": gate,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print(f"\n=== {TAG} Gate15 table ===")
    for row in gate.get("slots", []):
        flag = "PASS" if row["pass"] else "FAIL"
        print(
            f"{row['slot']:16s} | id={row['identical']:.3f} | "
            f"OCF={row['mean_ocf_vs_anchor']:.2f} | uniq={row['unique_glyphs']} | {flag}"
        )
    print(f"\nverdict={verdict} sha={sha}")
    print("ALLOW_KAGGLE_SUBMIT=False — no submit")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
