"""Modular full-bank Top-96 OOF / test logit cache for H9 simplex ensembling.

Caches are small (<8 MB) uint16 indices + float16 scores under
``runs/autoresearch/ensembles/``. H9 re-fits simplex weights on cached
2,748-way full-bank OOF without re-running adapters.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from siclink.autoresearch.champion import AR
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

ENS = AR / "ensembles"
ENS.mkdir(parents=True, exist_ok=True)

TOP_K = 96
# Empirical-Bayes R_in: 3→4 scaling for S3 in-session prototypes (documented scale)
S3_RIN_SCALE = 4.0 / 3.0


def cache_path(hyp: str, slot: str, kind: str) -> Path:
    """kind ∈ {oof, test}; slot like S3/mice1."""
    safe = hyp.replace("/", "_")
    return ENS / f"{safe}__{slot.replace('/', '_')}__{kind}_top{TOP_K}.npz"


def meta_path(hyp: str) -> Path:
    return ENS / f"{hyp.replace('/', '_')}__meta.json"


def save_top96(
    hyp: str,
    slot: str,
    kind: str,
    *,
    idx: np.ndarray,
    logits: np.ndarray,
    classes: np.ndarray | None = None,
    extra: dict | None = None,
) -> Path:
    """Persist sparse Top-96. idx uint16 (N,96), logits float16 (N,96)."""
    assert kind in ("oof", "test")
    idx = np.asarray(idx, dtype=np.uint16)
    logits = np.asarray(logits, dtype=np.float16)
    assert idx.ndim == 2 and idx.shape[1] == TOP_K
    assert logits.shape == idx.shape
    p = cache_path(hyp, slot, kind)
    payload = {"idx": idx, "logits": logits}
    if classes is not None:
        payload["classes"] = np.asarray(classes, dtype=np.int32)
    if extra:
        for k, v in extra.items():
            if isinstance(v, np.ndarray):
                payload[k] = v
    np.savez_compressed(p, **payload)
    meta = {
        "hyp": hyp,
        "slot": slot,
        "kind": kind,
        "n": int(idx.shape[0]),
        "top_k": TOP_K,
        "path": str(p),
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "bytes": p.stat().st_size,
        "s3_rin_scale": S3_RIN_SCALE if slot.startswith("S3") else 1.0,
    }
    if extra:
        meta["extra_keys"] = [k for k in extra if not isinstance(extra[k], np.ndarray)]
    mp = meta_path(hyp)
    blob = {}
    if mp.exists():
        blob = json.loads(mp.read_text(encoding="utf-8"))
    blob.setdefault("slots", {})[f"{slot}/{kind}"] = meta
    mp.write_text(json.dumps(blob, indent=2), encoding="utf-8")
    return p


def load_top96(hyp: str, slot: str, kind: str) -> dict | None:
    p = cache_path(hyp, slot, kind)
    if not p.exists():
        return None
    z = np.load(p)
    return {k: z[k] for k in z.files}


def list_cached_bases(min_slots: int = 1) -> list[str]:
    hyps = []
    for p in ENS.glob("*__meta.json"):
        try:
            blob = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if len(blob.get("slots", {})) >= min_slots:
            hyps.append(blob.get("hyp") or p.name.split("__")[0])
    return sorted(set(hyps))


def expand_sparse(idx: np.ndarray, logits: np.ndarray, n_classes: int) -> np.ndarray:
    """Materialize dense float32 logits from sparse Top-K (for small banks only)."""
    n = idx.shape[0]
    Z = np.full((n, n_classes), -1e6, dtype=np.float32)
    rows = np.arange(n)[:, None]
    Z[rows, idx.astype(np.int64)] = logits.astype(np.float32)
    return Z


def fit_simplex_weights(
    oof_stack: np.ndarray,
    y_idx: np.ndarray,
    *,
    n_steps: int = 200,
    lr: float = 0.2,
    temps: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Fit simplex w over M base models on OOF Top-dense logits (N, M, C) via CE.

    Returns (w, tau). Uses sparse-friendly dense only when C is manageable;
    callers should pass already row-z-scored logits.
    """
    # oof_stack: (N, M, C)
    n, m, c = oof_stack.shape
    w = np.ones(m, dtype=np.float64) / m
    tau = 1.0
    y = y_idx.astype(np.int64)
    for _ in range(n_steps):
        # blend
        Z = np.tensordot(w, oof_stack, axes=(0, 1))  # (N, C)
        Z = Z / max(tau, 1e-3)
        Z = Z - Z.max(1, keepdims=True)
        e = np.exp(Z)
        p = e / e.sum(1, keepdims=True)
        # grad w
        # dL/dw_k ≈ -mean( logit_k[y] - sum_j p_j logit_k[j] )
        g = np.zeros(m, dtype=np.float64)
        for k in range(m):
            Lk = oof_stack[:, k, :]
            g[k] = -np.mean(Lk[np.arange(n), y] - (p * Lk).sum(1))
        w = w - lr * g
        w = np.clip(w, 1e-6, None)
        w = w / w.sum()
        # simple tau grid nudge
        if temps is not None:
            best_tau, best_nll = tau, 1e9
            for t in temps:
                Zt = np.tensordot(w, oof_stack, axes=(0, 1)) / max(float(t), 1e-3)
                Zt = Zt - Zt.max(1, keepdims=True)
                pt = np.exp(Zt)
                pt = pt / pt.sum(1, keepdims=True)
                nll = -np.mean(np.log(pt[np.arange(n), y] + 1e-12))
                if nll < best_nll:
                    best_nll, best_tau = nll, float(t)
            tau = best_tau
    return w.astype(np.float32), float(tau)


def h9_blend_from_cache(
    base_hyps: list[str],
    slot: str,
    *,
    y_oof: np.ndarray | None = None,
    n_classes: int = 2748,
) -> dict:
    """Load OOF caches, fit simplex, apply to test Top-96 → blended sparse pred indices."""
    oof_mats = []
    test_idx = test_log = None
    for hyp in base_hyps:
        oof = load_top96(hyp, slot, "oof")
        te = load_top96(hyp, slot, "test")
        if oof is None or te is None:
            continue
        oof_mats.append(expand_sparse(oof["idx"], oof["logits"], n_classes))
        if test_idx is None:
            test_idx, test_log = te["idx"], te["logits"]
    if not oof_mats or y_oof is None:
        return {"ok": False, "reason": "missing_cache_or_labels"}
    stack = np.stack(oof_mats, 1)  # (N,M,C)
    # row-z each model
    for k in range(stack.shape[1]):
        mu = stack[:, k].mean(1, keepdims=True)
        sd = stack[:, k].std(1, keepdims=True).clip(1e-3)
        stack[:, k] = (stack[:, k] - mu) / sd
    w, tau = fit_simplex_weights(stack, y_oof, temps=np.array([0.5, 0.75, 1.0, 1.25]))
    # For test: expand each base, blend, take argmax (caller maps to glyphs)
    # Prefer using saved test dense via sparse expand of each hyp
    test_stack = []
    for hyp in base_hyps:
        te = load_top96(hyp, slot, "test")
        if te is None:
            continue
        test_stack.append(expand_sparse(te["idx"], te["logits"], n_classes))
    if not test_stack:
        return {"ok": False, "reason": "no_test"}
    Ts = np.stack(test_stack, 1)
    for k in range(Ts.shape[1]):
        mu = Ts[:, k].mean(1, keepdims=True)
        sd = Ts[:, k].std(1, keepdims=True).clip(1e-3)
        Ts[:, k] = (Ts[:, k] - mu) / sd
    Z = np.tensordot(w, Ts, axes=(0, 1)) / max(tau, 1e-3)
    pred = Z.argmax(1).astype(np.int64)
    return {"ok": True, "w": w, "tau": tau, "pred_class_idx": pred, "n_bases": len(w)}
