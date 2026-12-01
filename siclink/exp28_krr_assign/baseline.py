"""Exact port of the public 35.71766 KRR + Poisson-LL + Hungarian notebook.

Tag: TRANSDUCTIVE (block-level 1-to-1 assignment + Task-1 cross-session refinement).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from siclink.exp28_krr_assign.assets import load_CG
from siclink.exp28_krr_assign.features import (
    WINDOWS,
    assign,
    build_kernels,
    krr,
    poisson_ll,
    reliability,
)
from siclink.paths import ALLOW_KAGGLE_SUBMIT, resolve_official_root

assert ALLOW_KAGGLE_SUBMIT is False


@dataclass(frozen=True)
class BaselineConfig:
    w_emp_t2: float = 0.25
    beta_t1: float = 0.2
    lam: float = 1.0
    t1_sweeps: int = 20
    compliance_tag: str = "TRANSDUCTIVE"


def load_block(path: Path, U: int, windows: list[tuple[int, int]] | None = None) -> dict[str, Any]:
    wins = windows if windows is not None else WINDOWS
    d = np.load(path, allow_pickle=True)
    tp = d["trial_ptr"]
    nT = len(tp) - 1
    tr = np.repeat(np.arange(nT), np.diff(tp))
    tb = d["spike_samples"] // 300
    X = np.bincount(
        (tr * U + d["unit_index"]) * 25 + tb,
        minlength=nT * U * 25,
    ).reshape(nT, U, 25)
    X = np.stack([X[:, :, a:b].sum(2) for a, b in wins], 2).reshape(nT, -1).astype(np.float32)
    y = d["target"] if "target" in d.files else None
    return {
        "X": X,
        "gp": d["group_ptr"],
        "ids": np.asarray(d["sample_ids"]),
        "y": None if y is None else np.asarray(y, dtype=np.int64),
    }


def load_dataset_blocks(root: Path | None = None) -> tuple[dict, np.ndarray, np.ndarray, str]:
    root = Path(root) if root is not None else resolve_official_root()
    cat = json.loads((root / "catalog.json").read_text(encoding="utf-8"))
    D: dict[tuple, dict] = {}
    for e in cat["blocks"]:
        key = (e["split"] if e["split"] == "train" else e["task"], e["mouse"], e["session"])
        D[key] = load_block(root / e["path"], int(e["n_units"]))
    pics = np.load(root / "train" / "pictures.npz")["images"]
    GT = (pics >= 128).astype(np.float32)
    CG, chars = load_CG()
    return D, GT, CG, chars


def predict_mouse(
    mouse: str,
    D: dict,
    GT: np.ndarray,
    CG: np.ndarray,
    kern: dict,
    cfg: BaselineConfig,
    *,
    log=print,
) -> dict[str, np.ndarray]:
    """Return sample_id → crisp float32 {0,1} 64×64 prediction for one mouse."""
    t0 = time.time()
    pred: dict[str, np.ndarray] = {}
    tr = [D[("train", mouse, f"session{s}")] for s in range(1, 5)]
    emp, first = [], []
    for d in tr:
        e = np.zeros((2748, d["X"].shape[1]), np.float32)
        np.add.at(e, d["y"], d["X"])
        emp.append(e / 4)
        f = np.zeros_like(e)
        f[d["y"][::-1]] = d["X"][::-1]
        first.append(f)
    g = np.stack([e.mean(0) for e in emp])
    pool = np.mean([e / np.maximum(gs, 1e-3) for e, gs in zip(emp, g)], 0)
    pool_tr, pool_c = krr(pool, kern)
    fits, wts = [], []
    for si in range(4):
        own_tr, own_c = krr(emp[si], kern)
        fits.append((0.5 * own_tr + 0.5 * pool_tr * g[si], 0.5 * own_c + 0.5 * pool_c * g[si]))
        wts.append(reliability(emp[si], first[si], kern))

    # Task 3
    for si in range(4):
        d = D[("task3", mouse, f"session{si + 1}")]
        a = assign(poisson_ll(d["X"], 1, fits[si][0], wts[si]))
        for sid, c in zip(d["ids"], a):
            pred[str(sid)] = GT[c]

    # Task 2
    d = D[("task2", mouse, "session5")]
    cnt = np.add.reduceat(d["X"], d["gp"][:-1], axis=0)
    empm = np.mean(emp, 0)
    pm, _ = krr(empm, kern)
    w2 = reliability(empm, np.mean(first, 0), kern)
    base = (1 - cfg.w_emp_t2) * pm + cfg.w_emp_t2 * empm
    gain = np.clip((cnt.mean(0) / 4 + 1e-3) / (base.mean(0) + 1e-3), 0.25, 4)
    a = assign(poisson_ll(cnt, 4, base * gain, w2))
    for sid, c in zip(d["ids"], a):
        pred[str(sid)] = GT[c]

    # Task 1 + joint refinement
    blocks = [D[("task1", mouse, f"session{si + 1}")] for si in range(4)]
    C = [np.add.reduceat(b["X"], b["gp"][:-1], axis=0) for b in blocks]
    P = [fits[si][1] for si in range(4)]
    A = [assign(poisson_ll(C[si], 20, P[si], wts[si])) for si in range(4)]
    for sweep in range(cfg.t1_sweeps):
        changed = 0
        for si in range(4):
            e = np.zeros_like(P[si])
            for sj in range(4):
                if sj == si:
                    continue
                tmp = np.zeros_like(P[si])
                tmp[A[sj]] = C[sj] / 20
                e += tmp * (C[si].mean(0) + 1e-3) / (C[sj].mean(0) + 1e-3)
            a = assign(poisson_ll(C[si], 20, (1 - cfg.beta_t1) * P[si] + cfg.beta_t1 * e / 3, wts[si]))
            changed += int((a != A[si]).sum())
            A[si] = a
        log(f"{mouse} task1 sweep {sweep}: {changed} assignments changed")
        if changed == 0:
            break
    for b, a in zip(blocks, A):
        for sid, c in zip(b["ids"], a):
            pred[str(sid)] = CG[c]
    log(f"{mouse} done in {time.time() - t0:.0f}s")
    return pred


def predict_all(
    root: Path | None = None,
    cfg: BaselineConfig | None = None,
    *,
    log=print,
) -> tuple[dict[str, np.ndarray], dict]:
    """Full 30,200-sample prediction dict + metadata."""
    assert ALLOW_KAGGLE_SUBMIT is False
    cfg = cfg or BaselineConfig()
    D, GT, CG, chars = load_dataset_blocks(root)
    kern = build_kernels(GT, CG, lam=cfg.lam)
    pred: dict[str, np.ndarray] = {}
    for mouse in ("mice1", "mice2"):
        pred.update(predict_mouse(mouse, D, GT, CG, kern, cfg, log=log))
    meta = {
        "compliance_tag": cfg.compliance_tag,
        "w_emp_t2": cfg.w_emp_t2,
        "beta_t1": cfg.beta_t1,
        "lam": cfg.lam,
        "n_pred": len(pred),
        "cand_chars_len": len(chars),
        "notebook": "mufasasimon/siclink-identify-don-t-generate-lb-35-717",
        "public_lb_claimed": 35.71766,
        "external_assets": [
            {"name": "Noto Sans CJK SC Regular", "license": "SIL OFL", "use": "embedded Task-1 51px bbox-centred bitmaps"},
            {
                "name": "table-of-general-standard-chinese-characters",
                "license": "MIT",
                "url": "https://github.com/jaywcjlove/table-of-general-standard-chinese-characters",
            },
        ],
    }
    return pred, meta
