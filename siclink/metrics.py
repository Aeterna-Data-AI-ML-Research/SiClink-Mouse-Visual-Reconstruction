"""OCF evaluation with exact uint8 PNG round-trip parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .paths import ALLOW_KAGGLE_SUBMIT, find_repo_root, load_paths

assert ALLOW_KAGGLE_SUBMIT is False


def _ensure_vendor_on_path(participant_en: Path | None = None) -> Path:
    paths = load_paths()
    pkg = participant_en or paths.participant_en
    pkg_s = str(pkg)
    if pkg_s not in sys.path:
        sys.path.insert(0, pkg_s)
    return pkg


def float_to_uint8_png_pixels(pred: np.ndarray) -> np.ndarray:
    """Match ``src.submission.save_images`` quantization: clamp[0,1]→*255→round→uint8."""
    x = np.asarray(pred, dtype=np.float32)
    if x.ndim == 2:
        x = x[None]
    if x.ndim == 4 and x.shape[1] == 1:
        x = x[:, 0]
    if x.shape[-2:] != (64, 64):
        raise ValueError(f"Expected *x64x64, got {x.shape}")
    return np.clip(x, 0.0, 1.0).astype(np.float32).__mul__(255.0).round().astype(np.uint8)


def uint8_to_submission_float(u8: np.ndarray) -> np.ndarray:
    return np.asarray(u8, dtype=np.float32) / 255.0


def eval_ocf_uint8(
    pred_uint8: np.ndarray,
    gt_uint8: np.ndarray,
    *,
    device: str = "cpu",
    batch_size: int = 4,
) -> np.ndarray:
    """Score after PNG-parity uint8 quantization path.

    pred may be float [0,1] or uint8; both are forced through uint8 round-trip
    before ``score(pred/255, gt>=128)`` — matching host PNG decoding.
    """
    _ensure_vendor_on_path()
    from src.ocf.score import score

    pred = np.asarray(pred_uint8)
    gt = np.asarray(gt_uint8)
    if pred.dtype != np.uint8:
        pred = float_to_uint8_png_pixels(pred)
    if gt.ndim == 2:
        pred = pred if pred.ndim == 3 else pred[None]
        gt = gt[None]
    if pred.shape != gt.shape:
        raise ValueError(f"shape mismatch pred={pred.shape} gt={gt.shape}")
    pred_f = uint8_to_submission_float(pred)
    ref_b = (gt >= 128).astype(np.uint8)
    return score(pred_f, ref_b, device=device, batch_size=batch_size)


def equal_mean(s1: float, s2: float, s3: float) -> float:
    return float((s1 + s2 + s3) / 3.0)


def binarize_ref_uint8(gt: np.ndarray, thr: int = 128) -> np.ndarray:
    """Glyph bank / prediction crisp form matching host GT binarization display."""
    return ((np.asarray(gt) >= thr) * 255).astype(np.uint8)


def assert_mice_balance(items: list, *, task: str, tol: int = 0) -> dict[str, int]:
    """Official tasks are 50/50 mice1/mice2; assert for aggregation parity."""
    from collections import Counter

    c = Counter(it["mouse"] for it in items)
    n1, n2 = int(c.get("mice1", 0)), int(c.get("mice2", 0))
    if abs(n1 - n2) > tol:
        raise AssertionError(f"{task} mice imbalance mice1={n1} mice2={n2}")
    return {"mice1": n1, "mice2": n2, "total": n1 + n2}


def run_ocf_parity_benchmark(
    pred_uint8: np.ndarray,
    gt_uint8: np.ndarray,
    *,
    out_path: Path | None = None,
    batch_size: int = 8,
) -> dict[str, Any]:
    """CPU vs CUDA OCF parity on up to n pairs; CPU-only fallback is OK."""
    import time

    pred = np.asarray(pred_uint8, dtype=np.uint8)
    gt = np.asarray(gt_uint8, dtype=np.uint8)
    if pred.ndim == 2:
        pred, gt = pred[None], gt[None]
    n = len(pred)
    t0 = time.perf_counter()
    cpu = eval_ocf_uint8(pred, gt, device="cpu", batch_size=batch_size)
    t_cpu = time.perf_counter() - t0
    out: dict[str, Any] = {
        "n": n,
        "cpu_sec": t_cpu,
        "cpu_imgs_per_sec": n / max(t_cpu, 1e-9),
        "cuda_available": False,
        "max_abs_delta": None,
        "mean_abs_delta": None,
    }
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
    except Exception:
        cuda_ok = False
    out["cuda_available"] = cuda_ok
    if cuda_ok:
        t1 = time.perf_counter()
        gpu = eval_ocf_uint8(pred, gt, device="cuda", batch_size=batch_size)
        t_gpu = time.perf_counter() - t1
        delta = np.abs(cpu.astype(np.float64) - gpu.astype(np.float64))
        out.update(
            {
                "cuda_sec": t_gpu,
                "cuda_imgs_per_sec": n / max(t_gpu, 1e-9),
                "max_abs_delta": float(delta.max()),
                "mean_abs_delta": float(delta.mean()),
            }
        )
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def paired_bootstrap_equal_mean(
    s1: np.ndarray,
    s2: np.ndarray,
    s3: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap CI for Equal_Mean with independent task resampling (official agg)."""
    a1 = np.asarray(s1, dtype=np.float64).ravel()
    a2 = np.asarray(s2, dtype=np.float64).ravel()
    a3 = np.asarray(s3, dtype=np.float64).ravel()
    em = equal_mean(float(a1.mean()), float(a2.mean()), float(a3.mean()))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        m1 = a1[rng.integers(0, len(a1), size=len(a1))].mean()
        m2 = a2[rng.integers(0, len(a2), size=len(a2))].mean()
        m3 = a3[rng.integers(0, len(a3), size=len(a3))].mean()
        boots[i] = (m1 + m2 + m3) / 3.0
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"equal_mean": em, "ci95": [float(lo), float(hi)], "n_boot": n_boot}


def bootstrap_ci(
    scores: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Return mean, lo, hi of bootstrap CI for the mean."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if len(scores) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(scores)
    for i in range(n_boot):
        means[i] = scores[rng.integers(0, n, size=n)].mean()
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(scores.mean()), float(lo), float(hi)


def summarize_task_scores(
    scores_by_task: dict[str, np.ndarray],
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    out: dict[str, Any] = {"tasks": {}, "seed": seed, "n_boot": n_boot}
    means = []
    for task in ("task1", "task2", "task3", "S1", "S2", "S3"):
        if task not in scores_by_task:
            continue
        key = {"task1": "S1", "task2": "S2", "task3": "S3"}.get(task, task)
        m, lo, hi = bootstrap_ci(scores_by_task[task], n_boot=n_boot, seed=seed)
        out["tasks"][key] = {"mean": m, "ci95": [lo, hi], "n": int(len(scores_by_task[task]))}
        means.append(m)
    # Prefer S1/S2/S3 order
    s = [out["tasks"].get(k, {}).get("mean") for k in ("S1", "S2", "S3")]
    if all(v is not None and np.isfinite(v) for v in s):
        em = equal_mean(s[0], s[1], s[2])
        # bootstrap equal-mean by resampling each task then averaging
        rng = np.random.default_rng(seed)
        boots = []
        arrs = [np.asarray(scores_by_task.get(k) or scores_by_task.get(f"task{i}"), dtype=np.float64)
                for i, k in enumerate(("S1", "S2", "S3"), start=1)]
        # normalize keys
        a1 = np.asarray(scores_by_task.get("S1", scores_by_task.get("task1")), dtype=np.float64)
        a2 = np.asarray(scores_by_task.get("S2", scores_by_task.get("task2")), dtype=np.float64)
        a3 = np.asarray(scores_by_task.get("S3", scores_by_task.get("task3")), dtype=np.float64)
        for _ in range(n_boot):
            m1 = a1[rng.integers(0, len(a1), size=len(a1))].mean()
            m2 = a2[rng.integers(0, len(a2), size=len(a2))].mean()
            m3 = a3[rng.integers(0, len(a3), size=len(a3))].mean()
            boots.append((m1 + m2 + m3) / 3.0)
        lo, hi = np.quantile(boots, [0.025, 0.975])
        out["Equal_mean"] = {"mean": em, "ci95": [float(lo), float(hi)]}
    return out


def save_oof_artifacts(
    out_dir: Path,
    *,
    preds_uint8: np.ndarray,
    sample_ids: list[str] | np.ndarray,
    metrics: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"preds_uint8": np.asarray(preds_uint8, dtype=np.uint8), "sample_ids": np.asarray(sample_ids)}
    if extra:
        for k, v in extra.items():
            payload[k] = v
    np.savez_compressed(out_dir / "oof_preds.npz", **payload)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
