"""Scan EXPERIMENT_LEDGER for stranded Rung-2 winners and build a salvage job queue.

Excludes H2_S3_InSession_Shrinkage until the query-label leak is fixed.
Prioritizes HARD task clears, then per-(task,mouse) slot clears, then SOFT.
"""
from __future__ import annotations

import json
from pathlib import Path

from siclink.autoresearch.champion import AR, FLOORS, load_champion
from siclink.paths import ALLOW_KAGGLE_SUBMIT

assert ALLOW_KAGGLE_SUBMIT is False

LEDGER = AR / "EXPERIMENT_LEDGER.jsonl"

# Known invalid / non-real heads
BLOCKLIST_PREFIXES = (
    "H2_S3_InSession_Shrinkage",  # query-label leak in session_shrink
)


def _blocked(hyp: str) -> bool:
    return any(hyp.startswith(p) for p in BLOCKLIST_PREFIXES)


def scan_stranded(*, include_soft: bool = True) -> list[dict]:
    """Return salvage jobs sorted by priority (lower = sooner)."""
    if not LEDGER.exists():
        return []
    rows = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    milestones = {r.get("hyp") for r in rows if r.get("event") == "milestone"}
    # Also treat current champion winners as already banked
    champ = load_champion()
    banked = set(milestones)
    for t, h in champ.get("task_winners", {}).items():
        banked.add(h)

    jobs = []
    for r in rows:
        if r.get("event") != "rung2":
            continue
        hyp = r.get("hyp") or ""
        if _blocked(hyp):
            continue
        promote = r.get("promote") or []
        details = r.get("details") or {}
        for t in promote:
            info = details.get(t) or {}
            hard = bool(info.get("hard"))
            soft = bool(info.get("soft"))
            if not hard and not (include_soft and soft):
                continue
            # stranded if never milestoned under this hyp for this task
            key = f"{hyp}|{t}|{info.get('mean')}"
            jobs.append(
                {
                    "priority": 0 if hard else 2,
                    "hyp": hyp,
                    "task": t,
                    "hard": hard,
                    "soft": soft,
                    "mean": info.get("mean"),
                    "z": info.get("z"),
                    "fold0": info.get("fold0"),
                    "fold1": info.get("fold1"),
                    "delta": info.get("delta"),
                    "ts": r.get("ts"),
                    "cfg_hint": None,
                    "reason": "stranded_rung2_clear",
                    "key": key,
                }
            )

    # Dedup by hyp+task: prefer HARD, then higher mean
    best: dict[str, dict] = {}
    for j in jobs:
        k = f"{j['hyp']}|{j['task']}"
        cur = best.get(k)
        if cur is None:
            best[k] = j
            continue
        if j["hard"] and not cur["hard"]:
            best[k] = j
        elif j["hard"] == cur["hard"] and float(j["mean"] or 0) > float(cur["mean"] or 0):
            best[k] = j
    out = list(best.values())
    out.sort(key=lambda j: (j["priority"], -float(j["mean"] or 0)))
    return out


def jobs_to_daemon_queue(jobs: list[dict], cfg_by_hyp: dict | None = None) -> list[dict]:
    """Map salvage jobs to daemon-style worker payloads (Rung-3 timeout 2700s)."""
    cfg_by_hyp = cfg_by_hyp or {}
    defaults = {
        "H3_CSLS_Hubness_Debias": {"beta": 0.75, "tau": 0.75, "top_m": 32},
        "H4_Residual_dPCA_NoiseWhiten": {"noise_pcs": 4, "beta": 0.25, "tau": 1.0, "top_m": 32},
        "H9_Infinite_Mutator_And_Simplex_Ensembler": {
            "session_alpha": 0.55,
            "beta": 0.0,
            "tau": 1.0,
            "noise_pcs": 1,
            "top_m": 32,
            "huber": True,
        },
        "H5_S2_RepeatSNR_MultiWindow": {"huber": True, "beta": 0.35, "tau": 0.5, "top_m": 32},
        "H7_MultiScale_TCN_Contrastive": {"beta": 0.35, "tau": 1.0, "top_m": 32},
    }
    queue = []
    for j in jobs:
        cfg = dict(cfg_by_hyp.get(j["hyp"]) or defaults.get(j["hyp"]) or {"tau": 1.0, "top_m": 32})
        cfg["only_tasks"] = [j["task"]]
        queue.append(
            {
                "hyp": j["hyp"],
                "cfg": cfg,
                "timeout": 2700,
                "epochs": 8,
                "salvage": True,
                "meta": j,
            }
        )
    return queue


def write_salvage_manifest(path: Path | None = None) -> Path:
    path = path or (AR / "SALVAGE_QUEUE.json")
    jobs = scan_stranded()
    payload = {
        "n": len(jobs),
        "floors": {k: FLOORS[k] for k in ("S1", "S2", "S3")},
        "blocklist": list(BLOCKLIST_PREFIXES),
        "jobs": jobs,
        "daemon_queue": jobs_to_daemon_queue(jobs),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
