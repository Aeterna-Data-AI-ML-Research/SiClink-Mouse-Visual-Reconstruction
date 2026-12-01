#!/usr/bin/env python3
"""Sequential Stage-1 lever runner: wait for M0 cache → P1 → P2 → P3 → P4 → P5 → scoreboard.

Atomic 1-lever-at-a-time. Does not package or submit.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.update(MPLBACKEND="Agg", PYTHONUNBUFFERED="1", COPYFILE_DISABLE="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False
OUT = ROOT / "runs" / "exp28_krr_assign"
M0 = ROOT / ".cache_tmp" / "siclink_data_cache" / "exp28_krr_assign" / "m0_scores"
PY = os.environ.get("SICLINK_PYTHON", sys.executable)

SLOTS_T2T3 = [
    "T2_mice1_f0.npz",
    "T2_mice1_f1.npz",
    "T2_mice2_f0.npz",
    "T2_mice2_f1.npz",
    "T3_mice1_f0.npz",
    "T3_mice1_f1.npz",
    "T3_mice2_f0.npz",
    "T3_mice2_f1.npz",
]


def wait_m0(timeout_s: float = 7200):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if all((M0 / p).exists() for p in SLOTS_T2T3):
            print("[stage1] M0 cache ready", flush=True)
            return
        print(f"[stage1] waiting M0 cache… {time.time()-t0:.0f}s", flush=True)
        time.sleep(30)
    raise TimeoutError("M0 cache not ready")


def run(script: str):
    print(f"\n======== RUN {script} ========", flush=True)
    t0 = time.time()
    r = subprocess.run([PY, "-u", str(ROOT / "scripts" / script)], cwd=str(ROOT))
    print(f"======== EXIT {script} code={r.returncode} ({time.time()-t0:.0f}s) ========", flush=True)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def scoreboard():
    """Compact 6-slot executive scoreboard from ledger + M0."""
    import numpy as np

    from siclink.exp28_krr_assign.ledger import LEDGER_PATH

    m0 = {}
    for p in SLOTS_T2T3:
        z = np.load(M0 / p)
        task, mouse, fold = p.replace(".npz", "").split("_")
        # T2_mice1_f0
        parts = p.replace(".npz", "").split("_")
        slot = f"{parts[0]}/{parts[1]}"
        fold = int(parts[2][1:])
        m0[(slot, fold)] = float(z["ocf_mean"])

    # T1 from CP1 / CV if present
    cp1 = OUT / "CP1_CLOSE.json"
    t1 = {}
    if cp1.exists():
        j = json.loads(cp1.read_text())
        # only m1 f0 refine logged — leave T1 as MILESTONE historical unless full re-run
        t1[("T1/mice1", 0)] = j["t1_refine"]["ocf_refine"]

    # Latest KEEP per slot from ledger
    keeps = {}
    if LEDGER_PATH.exists():
        for line in LEDGER_PATH.read_text().splitlines():
            if not line.strip():
                continue
            e = json.loads(line)
            if e.get("verdict") != "KEEP":
                continue
            slot = e["slot"]
            keeps[slot] = e

    rows = []
    for task in ("T1", "T2", "T3"):
        for mouse in ("mice1", "mice2"):
            slot = f"{task}/{mouse}"
            b0 = m0.get((slot, 0))
            b1 = m0.get((slot, 1))
            if task == "T1":
                # fallback historical M0 table if no cache
                hist = {"T1/mice1": (54.822, 54.250), "T1/mice2": (41.187, 42.175)}
                b0, b1 = hist[slot]
            base = 0.5 * (b0 + b1) if b0 is not None else None
            k = keeps.get(slot)
            if k:
                ocf = k.get("ocf_2fold")
                delta = ocf - base if base is not None and ocf is not None else None
                rows.append(
                    {
                        "slot": slot,
                        "base": base,
                        "best": ocf,
                        "delta": delta,
                        "implied_lb_delta": (delta / 6.0) if delta is not None else None,
                        "paired_z": k.get("paired_z"),
                        "lever": k.get("lever_id"),
                        "verdict": "KEEP",
                    }
                )
            else:
                rows.append(
                    {
                        "slot": slot,
                        "base": base,
                        "best": base,
                        "delta": 0.0,
                        "implied_lb_delta": 0.0,
                        "paired_z": None,
                        "lever": "M0",
                        "verdict": "FLOOR",
                    }
                )

    # Equal-mean of task means
    def task_mean(prefix):
        vals = [r["best"] for r in rows if r["slot"].startswith(prefix) and r["best"] is not None]
        return float(sum(vals) / len(vals)) if vals else None

    em = None
    tvals = [task_mean("T1/"), task_mean("T2/"), task_mean("T3/")]
    if all(v is not None for v in tvals):
        em = sum(tvals) / 3.0
    m0_em = 34.167  # historical hybrid equal-mean
    board = {
        "compliance_tag": "TRANSDUCTIVE",
        "ALLOW_KAGGLE_SUBMIT": False,
        "runpod_spend_usd": 0.0,
        "rows": rows,
        "OCF_T1": tvals[0],
        "OCF_T2": tvals[1],
        "OCF_T3": tvals[2],
        "equal_mean": em,
        "delta_vs_M0_equal_mean": (em - m0_em) if em is not None else None,
        "implied_LB_delta_vs_M0": ((em - m0_em) / 1.0) if em is not None else None,  # equal-mean maps ~1:1 to LB
        "STOP": "awaiting approval before 87k refit / packaging / submit",
    }
    (OUT / "STAGE1_SCOREBOARD.json").write_text(json.dumps(board, indent=2))
    # markdown
    lines = [
        "# Stage-1 Executive Scoreboard — STOP",
        "",
        f"**Equal-Mean:** {em:.3f} (Δ vs M0 {m0_em}: {board['delta_vs_M0_equal_mean']:+.3f}) · RunPod $0.00",
        "",
        "| Slot | Base | Best | Δ | implied_LB_Δ | lever | verdict |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['slot']} | {r['base']:.3f} | {r['best']:.3f} | {r['delta']:+.3f} | "
            f"{(r['implied_lb_delta'] or 0):+.4f} | {r['lever']} | {r['verdict']} |"
        )
    lines += ["", "**STOP** before full 87k refit / packaging / Kaggle submit.", ""]
    (OUT / "STAGE1_SCOREBOARD.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    return board


def main():
    wait_m0()
    for script in (
        "run_exp28_p1_arousal.py",
        "run_exp28_p2_t2_adapt.py",
        "run_exp28_p3_t3_eb.py",
        "run_exp28_p4_ensemble.py",
        "run_exp28_p5_expocf.py",
    ):
        run(script)
    scoreboard()
    print("[stage1] DONE — STOP for approval", flush=True)


if __name__ == "__main__":
    main()
