"""Pareto per-task non-degradation promotion gates (inductive primary track)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .paths import ALLOW_KAGGLE_SUBMIT, find_repo_root

assert ALLOW_KAGGLE_SUBMIT is False

DEFAULT_GATES = {
    "track": "inductive",
    "equal_mean_min_lift": 0.5,
    "s1_floor": 12.0,
    "s1_max_drop": 1.0,
    "s2_max_drop": 1.5,
    "s3_max_drop": 1.5,
    "mice_equal_max_drop": 1.0,
}


def load_promotion_gates(path: Path | None = None) -> dict[str, Any]:
    root = find_repo_root()
    p = path or (root / "configs" / "promotion_gates.yaml")
    if not p.exists():
        return dict(DEFAULT_GATES)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out = dict(DEFAULT_GATES)
    out.update({k: v for k, v in data.items() if v is not None})
    return out


def evaluate_promotion(
    candidate: dict[str, Any],
    prior_best: dict[str, Any] | None,
    *,
    gates: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return pass/fail with per-rule details. Prior None → first baseline accepted as seed."""
    g = gates or load_promotion_gates()
    track = candidate.get("track", "inductive")
    checks = []
    ok = True

    def _add(name: str, passed: bool, detail: str):
        nonlocal ok
        checks.append({"rule": name, "passed": passed, "detail": detail})
        if not passed:
            ok = False

    if track != "inductive":
        return {
            "promote": False,
            "reason": "non-inductive track is logged separately; not primary promotion",
            "checks": checks,
            "track": track,
        }

    em = float(candidate["equal_mean"])
    s1, s2, s3 = float(candidate["S1"]), float(candidate["S2"]), float(candidate["S3"])
    m1 = float(candidate.get("mice1_equal", em))
    m2 = float(candidate.get("mice2_equal", em))

    if prior_best is None:
        return {
            "promote": True,
            "reason": "no prior_best — seed baseline",
            "checks": [{"rule": "seed", "passed": True, "detail": f"Equal_Mean={em:.3f}"}],
            "track": track,
        }

    pem = float(prior_best["equal_mean"])
    _add(
        "equal_mean_lift",
        em >= pem + float(g["equal_mean_min_lift"]),
        f"{em:.3f} >= {pem:.3f} + {g['equal_mean_min_lift']}",
    )
    s1_floor = max(float(g["s1_floor"]), float(prior_best["S1"]) - float(g["s1_max_drop"]))
    _add("s1_protect", s1 >= s1_floor, f"{s1:.3f} >= {s1_floor:.3f}")
    _add(
        "s2_nondeg",
        s2 >= float(prior_best["S2"]) - float(g["s2_max_drop"]),
        f"{s2:.3f} >= {float(prior_best['S2']) - float(g['s2_max_drop']):.3f}",
    )
    _add(
        "s3_nondeg",
        s3 >= float(prior_best["S3"]) - float(g["s3_max_drop"]),
        f"{s3:.3f} >= {float(prior_best['S3']) - float(g['s3_max_drop']):.3f}",
    )
    _add(
        "mice1_nondeg",
        m1 >= float(prior_best.get("mice1_equal", pem)) - float(g["mice_equal_max_drop"]),
        f"mice1 {m1:.3f}",
    )
    _add(
        "mice2_nondeg",
        m2 >= float(prior_best.get("mice2_equal", pem)) - float(g["mice_equal_max_drop"]),
        f"mice2 {m2:.3f}",
    )
    return {"promote": ok, "checks": checks, "track": track, "equal_mean": em}
