#!/usr/bin/env python3
"""Stage-2 compact 6-slot scoreboard (M0 vs V1/V2/V3) — STOP before 87k/submit."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from siclink.exp28_krr_assign.cv_harness import CACHE
from siclink.exp28_krr_assign.ledger import LEDGER_PATH
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
M0 = CACHE / "m0_scores"

# Post-CP1 floor (Stage-2 brief)
M0_FLOOR = {
    "T1/mice1": 54.536,
    "T1/mice2": 41.681,
    "T2/mice1": 32.123,
    "T2/mice2": 30.256,
    "T3/mice1": 24.298,
    "T3/mice2": 22.661,
}


def latest_keep_or_best(lever_prefix: str):
    """Per slot: latest ledger entry for lever with fold info."""
    by_slot = {}
    if not LEDGER_PATH.exists():
        return by_slot
    for line in LEDGER_PATH.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if not str(e.get("lever_id", "")).startswith(lever_prefix):
            continue
        slot = e["slot"]
        # prefer entries that have ocf_2fold
        by_slot[slot] = e
    return by_slot


def main():
    v1 = latest_keep_or_best("V1_")
    v2 = latest_keep_or_best("V2_")
    v3 = latest_keep_or_best("V3_")

    rows = []
    for slot, base in M0_FLOOR.items():
        candidates = []
        for name, store in (("V1", v1), ("V2", v2), ("V3", v3)):
            e = store.get(slot)
            if not e:
                continue
            ocf = e.get("ocf_2fold")
            if ocf is None and e.get("ocf_f0") is not None and e.get("ocf_f1") is not None:
                ocf = 0.5 * (e["ocf_f0"] + e["ocf_f1"])
            if ocf is None:
                continue
            candidates.append(
                {
                    "lever": e.get("lever_id"),
                    "tag": name,
                    "ocf": float(ocf),
                    "delta": float(ocf) - base,
                    "verdict": e.get("verdict"),
                    "paired_z": e.get("paired_z"),
                    "ocf_f0": e.get("ocf_f0"),
                    "ocf_f1": e.get("ocf_f1"),
                    "delta_f0": (e.get("ocf_f0") - e.get("ocf_base")) if e.get("ocf_f0") is not None and e.get("ocf_base") is not None else e.get("delta"),
                    "delta_f1": None,
                }
            )
        # For KEEP slots use V1 2fold; else M0
        keep = [c for c in candidates if c["verdict"] == "KEEP"]
        if keep:
            best = max(keep, key=lambda x: x["ocf"])
        elif candidates:
            # show best even if KILL for transparency, but scoreboard "Best" stays M0 unless KEEP
            best = {"lever": "M0", "tag": "M0", "ocf": base, "delta": 0.0, "verdict": "FLOOR", "paired_z": None, "ocf_f0": None, "ocf_f1": None, "delta_f0": 0.0, "delta_f1": 0.0}
            # annotate near-miss
            nm = max(candidates, key=lambda x: x["ocf"])
            best["near_miss"] = nm
        else:
            best = {"lever": "M0", "tag": "M0", "ocf": base, "delta": 0.0, "verdict": "FLOOR", "paired_z": None}
        rows.append({"slot": slot, "base": base, **best})

    def task_mean(prefix, key="ocf"):
        vals = [r[key] for r in rows if r["slot"].startswith(prefix) and r.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    em = float(np.mean([task_mean("T1/"), task_mean("T2/"), task_mean("T3/")]))
    em0 = 34.259
    board = {
        "compliance_tag": "TRANSDUCTIVE",
        "ALLOW_KAGGLE_SUBMIT": False,
        "runpod_spend_usd": 0.0,
        "M0_equal_mean": em0,
        "best_equal_mean": em,
        "delta_vs_M0": em - em0,
        "implied_LB_delta": em - em0,
        "rows": rows,
        "STOP": "awaiting approval before 87k refit / packaging / submit",
    }
    (OUT / "STAGE2_SCOREBOARD.json").write_text(json.dumps(board, indent=2, default=float))

    lines = [
        "# Stage-2 Executive Scoreboard — STOP",
        "",
        f"**Equal-Mean:** {em:.3f} (Δ vs M0 {em0}: {em-em0:+.3f}) · implied_LB_Δ ≈ {em-em0:+.3f} · RunPod $0.00",
        "",
        "| Slot | M0 | Best | Δ | implied_LB_Δ | paired_z | F0/F1 | lever | verdict |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        ild = r["delta"] / 6.0
        f01 = ""
        if r.get("ocf_f0") is not None and r.get("ocf_f1") is not None:
            f01 = f"{r['ocf_f0']:.2f}/{r['ocf_f1']:.2f}"
        z = r.get("paired_z")
        zs = f"{z:.2f}" if isinstance(z, (int, float)) else "—"
        lines.append(
            f"| {r['slot']} | {r['base']:.3f} | {r['ocf']:.3f} | {r['delta']:+.3f} | {ild:+.4f} | {zs} | {f01} | {r.get('lever','M0')} | {r.get('verdict')} |"
        )
    lines += [
        "",
        "**KEEP slots:** " + ", ".join(r["slot"] for r in rows if r.get("verdict") == "KEEP") or "(none)",
        "",
        "**STOP** before 87k refit / packaging / Kaggle submit. `ALLOW_KAGGLE_SUBMIT=False`.",
        "",
    ]
    md = "\n".join(lines)
    (OUT / "STAGE2_SCOREBOARD.md").write_text(md)
    print(md, flush=True)


if __name__ == "__main__":
    main()
