#!/usr/bin/env python3
"""Best-practice lever: MBR against hybrid Exact-OCF bank (not soft-IoU).

Inductive, full-fold Val-S2/S3, no TD. Compares to CHAMPION slots.
ALLOW_KAGGLE_SUBMIT=False.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.update(
    MPLBACKEND="Agg",
    COPYFILE_DISABLE="1",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
    FULL_FOLD="1",
    PYTHONUNBUFFERED="1",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.autoresearch.champion import FLOORS, load_champion  # noqa: E402
from siclink.autoresearch.closed_set_cv import (  # noqa: E402
    CACHE,
    pick_device,
    run_fold_head,
)
from siclink.features import load_pictures  # noqa: E402
from siclink.ocf_bank import ExactPairOCFMemo  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root  # noqa: E402
from siclink.postprocess import binarize_glyphs  # noqa: E402
from siclink.whitened_features import contour_pca_targets  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp09_exact_ocf_mbr"
OUT.mkdir(parents=True, exist_ok=True)

HYBRID = ROOT / ".cache_tmp" / "hybrid_exact_ocf_2748.npz"


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def paired_z(mean_new: float, mean_old: float, fold_spread: float) -> float:
    return (mean_new - mean_old) / max(fold_spread / 1.41421356237, 1e-3)


def load_S() -> np.ndarray:
    z = np.load(HYBRID)
    key = "S" if "S" in z.files else z.files[0]
    S = z[key].astype(np.float32)
    assert S.shape == (2748, 2748), S.shape
    np.fill_diagonal(S, 100.0)
    return S


def eval_task(task: str, S: np.ndarray, device, bin_pics, memo, targets) -> dict:
    cfg = {
        "beta": 0.25,
        "tau": 0.75,
        "top_m": 32,
        "only_tasks": [task],
        "full_fold": True,
        "huber": True,
    }
    folds = {}
    for fold in (0, 1):
        out = run_fold_head(
            fold=fold,
            head="H1_ExactOCF_MBR_hybridS",
            device=device,
            bin_pics=bin_pics,
            S=S,
            memo=memo,
            targets_emb=targets,
            epochs=8,
            cfg=cfg,
        )
        folds[f"fold{fold}"] = out
        for mouse in ("mice1", "mice2"):
            pm = out["per_mouse"][f"{mouse}/{task}"]
            log(f"fold{fold} {mouse}/{task} OCF={pm['ocf']:.3f} n={pm['n']}")
    # task mean
    f0 = float(folds["fold0"]["tasks"][task])
    f1 = float(folds["fold1"]["tasks"][task])
    mean = 0.5 * (f0 + f1)
    champ = load_champion()
    old = float(FLOORS[task])
    for mouse in ("mice1", "mice2"):
        slot = (champ.get("slots") or {}).get(f"{task}/{mouse}") or {}
        if slot.get("ocf_2fold") is not None:
            old = max(old, float(slot["ocf_2fold"]))
    delta = mean - old
    z = paired_z(mean, old, abs(f0 - f1))
    ff0, ff1 = FLOORS["fold0"][task], FLOORS["fold1"][task]
    task_pass = delta >= 0.30 and z >= 2.5 and f0 >= ff0 - 0.15 and f1 >= ff1 - 0.15
    splice = {}
    for mouse in ("mice1", "mice2"):
        v0 = float(folds["fold0"]["per_mouse"][f"{mouse}/{task}"]["ocf"])
        v1 = float(folds["fold1"]["per_mouse"][f"{mouse}/{task}"]["ocf"])
        m = 0.5 * (v0 + v1)
        slot_old = float(
            ((champ.get("slots") or {}).get(f"{task}/{mouse}") or {}).get("ocf_2fold")
            or FLOORS[task]
        )
        d = m - slot_old
        zz = paired_z(m, slot_old, abs(v0 - v1))
        ok = d >= 0.30 and zz >= 2.0 and v0 >= ff0 - 0.15 and v1 >= ff1 - 0.15
        splice[mouse] = {
            "mean": m,
            "old": slot_old,
            "delta": d,
            "z": zz,
            "fold0": v0,
            "fold1": v1,
            "pass_splice": bool(ok),
        }
    return {
        "task": task,
        "mean": mean,
        "fold0": f0,
        "fold1": f1,
        "old": old,
        "delta": delta,
        "z": z,
        "pass_task_refit": bool(task_pass),
        "splice": splice,
        "any_splice": any(s["pass_splice"] for s in splice.values()),
        "cfg": cfg,
    }


def main() -> int:
    assert HYBRID.exists(), HYBRID
    log(f"loading hybrid Exact-OCF S from {HYBRID}")
    S = load_S()
    device = pick_device()
    root = resolve_official_root(cache_tmp=True, repo=ROOT)
    bin_pics = binarize_glyphs(load_pictures(root))
    memo = ExactPairOCFMemo(CACHE / "exact_pair_ocf_memo.npz")
    # overlay memo into S where denser
    G = len(bin_pics)
    for (i, j), v in list(memo._dict.items()):
        if i < G and j < G:
            S[i, j] = max(S[i, j], float(v))
    np.fill_diagonal(S, 100.0)
    targets, _ = contour_pca_targets(bin_pics, d=384, device=device)

    summary = {"lever": "hybrid_exact_ocf_mbr", "allow_kaggle_submit": False, "tasks": {}}
    # S3 first (weak slot), then S2 if time — S2 already strong H1
    for task in ("S3", "S2"):
        log(f"=== Exact-OCF MBR full-fold {task} ===")
        t0 = time.perf_counter()
        row = eval_task(task, S, device, bin_pics, memo, targets)
        row["elapsed_sec"] = time.perf_counter() - t0
        summary["tasks"][task] = row
        log(
            f"{task} mean={row['mean']:.3f} old={row['old']:.3f} "
            f"Δ={row['delta']:+.3f} z={row['z']:.2f} "
            f"task_pass={row['pass_task_refit']} splice={row['any_splice']}"
        )
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
        if task == "S3" and not row["pass_task_refit"] and not row["any_splice"]:
            # still run S2 — metric-aligned decode may lift the strong slot further
            continue
    memo.save()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    ok = any(
        t.get("pass_task_refit") or t.get("any_splice")
        for t in summary["tasks"].values()
    )
    log("PROMOTE_OK" if ok else "NO_PROMOTE")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
