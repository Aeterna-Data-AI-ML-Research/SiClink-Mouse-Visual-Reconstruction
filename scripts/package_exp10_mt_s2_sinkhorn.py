#!/usr/bin/env python3
"""exp10_mt_s2_sinkhorn: TRANSDUCTIVE Sinkhorn τ=0.5 on exp10_mt_v2 task2 + bit-exact exp05 S1/S3.

ALLOW_KAGGLE_SUBMIT=False — package + Gate15 only, do NOT upload.
Tag: TRANSDUCTIVE (docs/compliance.md).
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
from siclink.ocf_bank import ExactPairOCFMemo, row_zscore  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.whitened_features import (  # noqa: E402
    contour_pca_targets,
    embed_whitened,
    fit_whitened_centroids,
    rank_gauss_block,
)

assert ALLOW_KAGGLE_SUBMIT is False

TAG = "TRANSDUCTIVE"
OUT = ROOT / "runs" / "exp10_mt_s2_sinkhorn"
DEST = ROOT / "submissions" / "exp10_mt_s2_sinkhorn"
ANCHOR = ROOT / "submissions" / "exp05_inductive"
ANCHOR_PNG = ANCHOR / "submission.zip"
ANCHOR_KAG = ANCHOR / "kaggle_submission.zip"
HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"
SCRATCH = ROOT / ".cache_tmp" / "exp10_mt_s2_sinkhorn_png"
EXP05_SHA = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"
EXPECTED = {"task1": 2720, "task2": 5496, "task3": 21984}

W_3VIEW = (0.45, 0.35, 0.20)
TOP_M, TAU_SK, N_SK_ITERS = 32, 0.5, 20
N_REP, N_K4, N_K9 = 16, 3, 2
EPOCHS_CHAMP, EPOCHS_MT, SEED = 8, 6, 0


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


def load_S(memo, G: int = 2748) -> np.ndarray:
    z = np.load(HYBRID)
    S = z["S" if "S" in z.files else z.files[0]].astype(np.float32)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    return S


def sinkhorn_knopp(L: np.ndarray, tau: float, n_iters: int = 20) -> np.ndarray:
    """Entropic Sinkhorn on row-zscored logits → row-stochastic P."""
    Lz = row_zscore(L)
    M = Lz / float(tau)
    M = M - M.max(axis=1, keepdims=True)
    P = np.exp(M, dtype=np.float64)
    for _ in range(n_iters):
        P /= P.sum(axis=1, keepdims=True).clip(1e-12)
        P /= P.sum(axis=0, keepdims=True).clip(1e-12)
    P /= P.sum(axis=1, keepdims=True).clip(1e-12)
    return P.astype(np.float32)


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
            pick = rng.choice(R, size=min(8, R), replace=False)
            X9.append(stack[gi, pick].mean(0))
            y9.append(classes[gi])
    return (
        np.concatenate([X1, np.stack(X4), np.stack(X9)], 0),
        np.concatenate([y1, np.asarray(y4, np.int64), np.asarray(y9, np.int64)], 0),
    )


def train_mouse(mouse: str, root, targets, device):
    """Full-bank exp10_mt_v2 trainer (identical hyperparams / seed)."""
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
    log(f"  train {time.perf_counter() - t0:.1f}s n_mt={len(y_mt)}")
    return {
        "st": st,
        "st_cz": st_cz,
        "model_mt": model_mt,
        "model_cz": model_cz,
        "p_mt": p_mt,
        "p_cz": p_cz,
        "classes": classes,
    }


def predict_task2_sinkhorn(models, root, bin_pics, S, device, scratch: Path) -> list[str]:
    """Per-mouse 2748×2748 Sinkhorn(τ=0.5) → Exact-OCF soft_mbr → crisp PNGs."""
    task_dir = scratch / "task2"
    task_dir.mkdir(parents=True, exist_ok=True)
    ids_all: list[str] = []
    for block in iter_blocks(root, split="test", task="task2"):
        mouse = block.mouse
        assert block.session == "session5", (mouse, block.session)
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
        assert L.shape == (2748, 2748), L.shape
        # TRANSDUCTIVE: Entropic Sinkhorn on row-zscored L (never mix mice)
        P = sinkhorn_knopp(L, tau=TAU_SK, n_iters=N_SK_ITERS)
        Zi = np.log(P + 1e-12).astype(np.float32)
        pred = soft_mbr(Zi, m["classes"], S, tau=1.0, top_m=TOP_M, K=64)
        for sid, pid in zip(block.sample_ids, pred):
            img = ((bin_pics[int(pid)] >= 128) * 255).astype(np.uint8)
            Image.fromarray(img).convert("L").save(task_dir / f"{sid}.png")
            ids_all.append(str(sid))
        log(f"  pred task2 {mouse}/{block.session} n={len(block)} {TAG} sinkhorn τ={TAU_SK}")
    ids_all = sorted(ids_all)
    assert len(ids_all) == EXPECTED["task2"], len(ids_all)
    return ids_all


def main() -> int:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run.log").write_text("")
    log(f"{TAG} exp10_mt_s2_sinkhorn start ALLOW_KAGGLE_SUBMIT=False")

    assert ANCHOR_PNG.exists() and ANCHOR_KAG.exists()
    assert HYBRID.exists(), HYBRID
    sha_anchor = sha256_file(ANCHOR_KAG)
    assert sha_anchor == EXP05_SHA, sha_anchor
    assert sha_anchor.startswith("2f703a21")
    # User Step1: base zip present (SHA check is on kaggle zip = 2f703a21…)
    assert ANCHOR_PNG.exists()

    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    assert len(bin_pics) == 2748
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    S = load_S(memo)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    models = {mouse: train_mouse(mouse, root, targets, device) for mouse in ("mice1", "mice2")}

    if SCRATCH.exists():
        shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True)
    ids2 = predict_task2_sinkhorn(models, root, bin_pics, S, device, SCRATCH)
    memo.save()

    # --- splice: exp05 task1+task3 bit-exact + Sinkhorn task2 ---
    if DEST.exists():
        shutil.rmtree(DEST, ignore_errors=True)
        if DEST.exists():
            subprocess.run(["rm", "-rf", str(DEST)], check=False)
    DEST.mkdir(parents=True)

    tmp = Path("/tmp/exp10_mt_s2_sinkhorn_pack")
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    tmp_png = tmp / "submission.zip"

    counts = {"task1": 0, "task2": 0, "task3": 0}
    log("splicing zip: exp05 task1/task3 + Sinkhorn task2…")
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
    log(f"counts={counts}")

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
    assert sha != EXP05_SHA, "must differ from exp05 (task2 Sinkhorn)"
    assert not sha.startswith("2f703a21")

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        pass

    (DEST / "README.md").write_text(
        f"""# exp10_mt_s2_sinkhorn — {TAG} Sinkhorn task2 + bit-exact exp05 S1/S3

- tag: **`{TAG}`** (`docs/compliance.md`)
- git_sha: `{git_sha}`
- ALLOW_KAGGLE_SUBMIT: **False**
- task1/task3: bit-exact from `submissions/exp05_inductive` (`2f703a21…`)
- task2: exp10_mt_v2 fused logits → Entropic Sinkhorn-Knopp (`τ={TAU_SK}`, `n_iters={N_SK_ITERS}`)
  per-mouse `2748×2748` → Exact-OCF soft_mbr on `hybrid_exact_ocf_2748.npz`
- kaggle SHA256: `{sha}`

## Reproduce

```bash
PYTHONPATH=. python scripts/package_exp10_mt_s2_sinkhorn.py
PYTHONPATH=. python scripts/verify_submission.py --dir submissions/exp10_mt_s2_sinkhorn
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
    # Extra user asserts: task1+task3 identical==1; task2 uniq>=1000
    extra_ok = True
    for row in gate.get("slots", []):
        slot = row["slot"]
        if slot.startswith("task1/") or slot.startswith("task3/"):
            if abs(float(row["identical"]) - 1.0) > 1e-9 or float(row["mean_ocf_vs_anchor"]) < 99.99:
                extra_ok = False
                log(f"EXTRA FAIL {slot} identical/OCF")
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
        "tau_sk": TAU_SK,
        "n_sk_iters": N_SK_ITERS,
        "counts": counts,
        "sources": {
            "task1": "exp05_inductive",
            "task2": "exp10_mt_v2_logits+sinkhorn_tau0.5",
            "task3": "exp05_inductive",
        },
        "gate15": gate,
        "elapsed_s": time.perf_counter() - t0,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (DEST / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # Print Gate15 table for user
    print(f"\n=== {TAG} Gate15 table ===")
    print(f"{'slot':16s} | identical | mean_OCF_vs_anchor | unique_glyphs | ink    | PASS/FAIL")
    for row in gate.get("slots", []):
        flag = "PASS" if row["pass"] else "FAIL"
        print(
            f"{row['slot']:16s} | {row['identical']:9.3f} | {row['mean_ocf_vs_anchor']:17.2f} | "
            f"{row['unique_glyphs']:13d} | {row['ink']:6.4f} | {flag}"
        )
    print(f"\nverdict={verdict} sha={sha}")
    print("ALLOW_KAGGLE_SUBMIT=False — no submit")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
