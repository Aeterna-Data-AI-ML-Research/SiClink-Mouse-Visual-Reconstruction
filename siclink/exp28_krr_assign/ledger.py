"""Experiment ledger helpers for Exp28."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

LEDGER_PATH = Path(__file__).resolve().parents[2] / "runs" / "exp28_krr_assign" / "EXPERIMENT_LEDGER.jsonl"


def _json_safe(x: Any) -> Any:
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def append_ledger(entry: dict) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    e = dict(entry)
    if "delta" in e and "implied_lb_delta" not in e:
        e["implied_lb_delta"] = float(e["delta"]) / 6.0 if e["delta"] is not None else None
    with LEDGER_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(_json_safe(e)) + "\n")


def slot_verdict(*, delta_f0: float, delta_f1: float, z_f0: float, z_f1: float) -> str:
    """Promote iff both folds improve and each fold paired z >= 2.5."""
    if delta_f0 > 0 and delta_f1 > 0 and z_f0 >= 2.5 and z_f1 >= 2.5:
        return "KEEP"
    return "KILL"
