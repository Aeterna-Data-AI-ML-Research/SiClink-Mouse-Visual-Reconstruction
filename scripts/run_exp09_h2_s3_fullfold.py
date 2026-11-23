#!/usr/bin/env python3
"""exp09 lever: leak-fixed H2 S3 in-session shrink on FULL Val-S3 (no n≤400).

ALLOW_KAGGLE_SUBMIT=False. Does not upload. If 2-fold clears Δ≥+0.30 and z≥2.5
vs CHAMPION S3 floor, prints PROMOTE_OK (caller may run full-bank S3 refit).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["COPYFILE_DISABLE"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["FULL_FOLD"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.autoresearch.champion import AR, FLOORS, load_champion  # noqa: E402
from siclink.autoresearch.closed_set_cv import two_fold_eval  # noqa: E402
from siclink.paths import ALLOW_KAGGLE_SUBMIT  # noqa: E402

assert ALLOW_KAGGLE_SUBMIT is False

OUT = ROOT / "runs" / "exp09_h2_s3"
OUT.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with (OUT / "run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def paired_z(mean_new: float, mean_old: float, fold_spread: float) -> float:
    se = max(fold_spread / 1.41421356237, 1e-3)
    return (mean_new - mean_old) / se


def main() -> int:
    cfg = {
        "session_alpha": 0.5,
        "tau": 0.5,
        "beta": 0.25,
        "only_tasks": ["S3"],
        "top_m": 32,
        "full_fold": True,
        "huber": True,
    }
    log(f"start H2_S3 full_fold cfg={cfg}")
    t0 = time.perf_counter()
    cv = two_fold_eval("H2_S3_InSession_Shrinkage", cfg, epochs=8)
    # also write under runs/exp09
    (OUT / "cv_H2_S3_fullfold.json").write_text(json.dumps(cv, indent=2, default=str))
    tf = cv["two_fold"]["S3"]
    champ = load_champion()
    old = float(FLOORS["S3"])
    # beat current champion S3 slot if higher
    for mouse in ("mice1", "mice2"):
        slot = champ.get("slots", {}).get(f"S3/{mouse}", {})
        if slot.get("ocf_2fold") is not None:
            old = max(old, float(slot["ocf_2fold"]))
    mean, f0, f1 = float(tf["mean"]), float(tf["fold0"]), float(tf["fold1"])
    delta = mean - old
    z = paired_z(mean, old, float(tf["delta_folds"]))
    # assert full sizes present
    for fold in ("fold0", "fold1"):
        for mouse in ("mice1", "mice2"):
            pm = cv["folds"][fold]["per_mouse"][f"{mouse}/S3"]
            assert int(pm["n"]) == 7224, pm
            assert pm.get("full_fold") is True, pm
    gate = {
        "mean": mean,
        "old": old,
        "delta": delta,
        "z": z,
        "fold0": f0,
        "fold1": f1,
        "agents_gate": {"delta_ge_0_30": delta >= 0.30, "z_ge_2_5": z >= 2.5},
        "pass_refit_gate": bool(delta >= 0.30 and z >= 2.5),
        "elapsed_sec": time.perf_counter() - t0,
        "allow_kaggle_submit": False,
    }
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2))
    log(f"S3 mean={mean:.4f} old={old:.4f} Δ={delta:+.4f} z={z:.3f} pass={gate['pass_refit_gate']}")
    if gate["pass_refit_gate"]:
        log("PROMOTE_OK — eligible for full-bank S3 refit (still no submit)")
        return 0
    log("NO_PROMOTE — keep champion S3 floor")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
