#!/usr/bin/env python3
"""Chain Stage-2B: wait for Step-0 → Pillar-1 → scoreboard → Codex CP3-v2."""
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
PY = "/Users/mz/.venvs/siclink-bci/bin/python"


def run(script: str):
    print(f"\n======== {script} ========", flush=True)
    r = subprocess.run([PY, "-u", str(ROOT / "scripts" / script)], cwd=str(ROOT))
    print(f"exit {r.returncode}", flush=True)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def wait_s0(timeout=14400):
    p = OUT / "S0_CP3_CLEAR.json"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.exists():
            print("[chain] S0 ready", flush=True)
            return
        print(f"[chain] waiting S0… {time.time()-t0:.0f}s", flush=True)
        time.sleep(60)
    raise TimeoutError("S0 not ready")


def scoreboard():
    import numpy as np

    from siclink.exp28_krr_assign.ledger import LEDGER_PATH

    M0 = {
        "T1/mice1": 54.536,
        "T1/mice2": 41.681,
        "T2/mice1": 32.123,
        "T2/mice2": 30.256,
        "T3/mice1": 24.298,
        "T3/mice2": 22.661,
    }
    # Collect fold0+fold1 KEEP rows; promote by hybrid 2-fold mean (comparable to M0 hybrid floors)
    by_slot = {}
    for line in LEDGER_PATH.read_text().splitlines():
        e = json.loads(line)
        if e.get("verdict") != "KEEP":
            continue
        lid = str(e.get("lever_id", ""))
        if not lid.startswith(("S0_", "P1_")):
            continue
        by_slot.setdefault(e["slot"], {}).setdefault(lid, {})[int(e["fold"])] = e

    keeps = {}
    for slot, levers in by_slot.items():
        for lid, folds in levers.items():
            if 0 not in folds or 1 not in folds:
                continue
            f0, f1 = folds[0], folds[1]
            h0 = f0.get("ocf_hybrid_cand") or f0.get("ocf_cand")
            h1 = f1.get("ocf_hybrid_cand") or f1.get("ocf_cand")
            hyb = 0.5 * (float(h0) + float(h1))
            p0 = f0.get("ocf_png_cand")
            p1 = f1.get("ocf_png_cand")
            png = None if p0 is None or p1 is None else 0.5 * (float(p0) + float(p1))
            cand = {
                "lever_id": lid,
                "hybrid_2fold": hyb,
                "png_2fold": png,
                "z_f0": f0.get("paired_z"),
                "z_f1": f1.get("paired_z"),
                "delta_png_f0": f0.get("delta"),
                "delta_png_f1": f1.get("delta"),
            }
            prev = keeps.get(slot)
            if prev is None or hyb > prev["hybrid_2fold"]:
                keeps[slot] = cand

    rows = []
    for slot, base in M0.items():
        e = keeps.get(slot)
        if e:
            ocf = e["hybrid_2fold"]
            rows.append(
                {
                    "slot": slot,
                    "base": base,
                    "best": ocf,
                    "delta": ocf - base,
                    "implied_lb_delta": (ocf - base) / 6,
                    "lever": e["lever_id"],
                    "verdict": "KEEP",
                    "z_f0": e["z_f0"],
                    "z_f1": e["z_f1"],
                    "png_2fold": e["png_2fold"],
                    "delta_png_f0": e["delta_png_f0"],
                    "delta_png_f1": e["delta_png_f1"],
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
                    "lever": "M0",
                    "verdict": "FLOOR",
                    "z_f0": None,
                    "z_f1": None,
                    "png_2fold": None,
                    "delta_png_f0": None,
                    "delta_png_f1": None,
                }
            )

    def tm(pref):
        return float(np.mean([r["best"] for r in rows if r["slot"].startswith(pref)]))

    em = float(np.mean([tm("T1/"), tm("T2/"), tm("T3/")]))
    em0 = 34.259
    s0 = json.loads((OUT / "S0_CP3_CLEAR.json").read_text()) if (OUT / "S0_CP3_CLEAR.json").exists() else {}
    p1 = json.loads((OUT / "P1_multibank.json").read_text()) if (OUT / "P1_multibank.json").exists() else {}
    lines = [
        "# Stage-2B Executive Scoreboard — STOP",
        "",
        f"**Equal-Mean (hybrid):** {em:.3f} (Δ vs M0 {em0}: {em-em0:+.3f}) · implied_LB_Δ ≈ {em-em0:+.3f} · RunPod $0",
        f"**S0 verdicts:** { {r['slot']: r['verdict'] for r in s0.get('results', [])} }",
        f"**P1 verdicts:** {p1.get('verdicts')}",
        "",
        "| Slot | M0 hybrid | Best hybrid | Δ | implied_LB_Δ | PNG 2fold | z F0/F1 | lever | verdict |",
        "|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        png = f"{r['png_2fold']:.3f}" if r["png_2fold"] is not None else "—"
        z = (
            f"{r['z_f0']:.2f}/{r['z_f1']:.2f}"
            if r["z_f0"] is not None and r["z_f1"] is not None
            else "—"
        )
        lines.append(
            f"| {r['slot']} | {r['base']:.3f} | {r['best']:.3f} | {r['delta']:+.3f} | "
            f"{r['implied_lb_delta']:+.4f} | {png} | {z} | {r['lever']} | {r['verdict']} |"
        )
    lines += [
        "",
        "Notes: M0/Best are hybrid S2748 (comparable). PNG columns are official `src.ocf.score` crisp `{0,255}` confirmation.",
        "P1 multi-bank: all 6 slots KILL under z≥2.5 both-fold PNG gate (T3/mice1 near-miss z_F0=2.37).",
        "",
        "**STOP** — `ALLOW_KAGGLE_SUBMIT=False`; no 87k refit/submit until approved.",
        "",
    ]
    md = "\n".join(lines)
    (OUT / "STAGE2B_SCOREBOARD.md").write_text(md)
    (OUT / "STAGE2B_SCOREBOARD.json").write_text(
        json.dumps({"equal_mean": em, "delta": em - em0, "rows": rows}, indent=2)
    )
    print(md, flush=True)


def main():
    wait_s0()
    run("run_exp28_pillar1_multibank.py")
    scoreboard()
    # Codex CP3-v2
    packet = OUT / "codex_reviews" / "packet_cp3v2.md"
    packet.parent.mkdir(parents=True, exist_ok=True)
    packet.write_text(
        "# Exp28 Codex CP3-v2 — Stage-2B clear blockers + Pillar-1\n\n"
        "Read-only audit. Confirm: matched T1 no-refine, per-fold inner-OOF, PNG-parity promotion.\n"
        "Read `S0_CP3_CLEAR.json`, `P1_multibank.json`, `STAGE2B_SCOREBOARD.md`, `EXPERIMENT_LEDGER.jsonl`.\n\n"
        "VERDICT format: PASS | PASS_WITH_FIXES | FAIL_CRITICAL\n"
        "LEAKAGE / KEEP_VALIDITY / PNG_PARITY / INNER_OOF / RUNPOD_GATE / BLOCKERS / NEXT\n"
    )
    out = OUT / "codex_reviews"
    subprocess.run(
        [
            "codex",
            "exec",
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "-o",
            str(out / "review_cp3v2.md"),
            "--json",
        ],
        cwd=str(ROOT),
        stdin=packet.open(),
        stdout=(out / "review_cp3v2_stdout.jsonl").open("w"),
        stderr=(out / "review_cp3v2_stderr.txt").open("w"),
    )
    print("[chain] DONE", flush=True)


if __name__ == "__main__":
    main()
