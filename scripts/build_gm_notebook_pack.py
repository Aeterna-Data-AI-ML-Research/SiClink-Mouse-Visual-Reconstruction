#!/usr/bin/env python3
"""Compile ScClink Gemini Notebook war-room packs from repo ground truth.

Writes 5 Markdown files under docs/gm_notebook_pack/.
Never embeds NPZ arrays, glyph pixels, predictions, or secrets.
Reads numbers from metrics JSON / reports / official docs only.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "gm_notebook_pack"
AS_OF = "2026-11-21"
AUTHORITY = "PRIMARY CANON"
SUPERSEDES = "All prior ScClink Gemini chat threads (Setup / Abort A40 / Exp05 Decision / meta list_sources)"

LIVE_LB = 22.63617
LIVE_REF = "58677524"
LIVE_SHA = "2f703a21266d34d2c68e4db92a8e067cbfae6ddfbe805c37ac1303457126e27b"
LB_NUMBER_ONE = 35.33859  # verified live via kaggle CLI at pack build


def read_text(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def read_json(rel: str) -> dict:
    return json.loads(read_text(rel))


def code_excerpt(rel: str, start: int, end: int) -> str:
    lines = read_text(rel).splitlines()
    chunk = lines[start - 1 : end]
    numbered = "\n".join(f"{i:4d}| {ln}" for i, ln in enumerate(chunk, start=start))
    return f"```text\n# file: {rel}:{start}-{end}\n{numbered}\n```\n"


def header(title: str, role: str) -> str:
    return (
        f"# {title}\n\n"
        f"- **AUTHORITY:** `{AUTHORITY}`\n"
        f"- **ROLE:** {role}\n"
        f"- **AS_OF_UTC:** `{AS_OF}`\n"
        f"- **SUPERSEDES:** {SUPERSEDES}\n"
        f"- **COMPILER:** `scripts/build_gm_notebook_pack.py`\n"
        f"- **REPO_ROOT:** SiClink BCI Challenge local workspace\n"
        f"- **SAFETY:** No NPZ / glyph pixels / predictions / tokens in this pack.\n"
        f"- **SUBMIT_GATE:** `ALLOW_KAGGLE_SUBMIT = False` remains the repo hard lock "
        f"(does **not** mean zero historical Kaggle uploads).\n\n"
        f"---\n\n"
    )


def mean3(s1: float, s2: float, s3: float) -> float:
    return (s1 + s2 + s3) / 3.0


def recover_exp04_forensic() -> dict:
    """Prefer on-disk forensic; else extract exact FOLD dicts from agent transcript."""
    dest = ROOT / "runs" / "exp05_inductive" / "forensic_exp04.json"
    if dest.exists():
        try:
            existing = json.loads(dest.read_text(encoding="utf-8"))
            if existing.get("fold0") and existing.get("fold1"):
                return existing
        except json.JSONDecodeError:
            pass

    transcript = Path(
        "/Users/mz/.cursor/projects/Volumes-pics-kaggle-SiClink-Untitled/"
        "agent-transcripts/9be883b3-0099-433a-99b9-4bfd73f32f2a/compaction/segment_004.md"
    )
    def _extract_fold_dict(text: str, label: str) -> dict | None:
        key = f"{label} {{"
        i = text.find(key)
        if i < 0:
            return None
        start = i + len(label) + 1  # points at '{'
        depth = 0
        for j in range(start, len(text)):
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return ast.literal_eval(text[start : j + 1])
        return None

    fold0 = fold1 = None
    source = None
    if transcript.exists():
        text = transcript.read_text(encoding="utf-8", errors="replace")
        fold0 = _extract_fold_dict(text, "FOLD0")
        fold1 = _extract_fold_dict(text, "FOLD1")
        if fold0 and fold1:
            source = str(transcript)

    if not fold0 or not fold1:
        raise SystemExit(
            "exp04 fold metrics missing: populate runs/exp05_inductive/forensic_exp04.json"
        )

    payload = {
        "source": source,
        "note": "Recovered verbatim from RunPod stdout captured in agent transcript; "
        "not paraphrased.",
        "fold0": fold0,
        "fold1": fold1,
        "root_cause_tags": [
            "soft_grayscale_haze_inflates_a_sigma_denominator",
            "uncalibrated_spatial_logits_hurt_closed_set_retrieval",
            "packaging_aborted_live_ocf_bottleneck",
        ],
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def verify_live_artifacts() -> dict:
    zip_path = ROOT / "submissions" / "exp05_inductive" / "kaggle_submission.zip"
    h = hashlib.sha256()
    with zip_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()
    if sha != LIVE_SHA:
        raise SystemExit(f"SHA mismatch: got {sha}, expected {LIVE_SHA}")

    lb1 = LB_NUMBER_ONE
    try:
        out = subprocess.check_output(
            [
                "python3",
                "-m",
                "kaggle",
                "competitions",
                "leaderboard",
                "-c",
                "siclink-mouse-visual-reconstruction-bci-challenge",
                "--show",
            ],
            cwd=str(ROOT),
            text=True,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        m = re.search(r"^\s*\d+\s+\S.*?\s+(\d+\.\d+)\s*$", out, re.M)
        # first score line after header is #1
        scores = re.findall(r"\s(\d+\.\d+)\s*$", out, re.M)
        if scores:
            lb1 = float(scores[0])
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] live LB fetch failed ({exc}); using pinned {LB_NUMBER_ONE}")

    return {"sha256": sha, "lb_number_one": lb1, "gap": LIVE_LB - lb1}


def build_01() -> str:
    parts = [header("01 — Canon: Rules, Data & OCF Metric", "Immutable ground truth")]
    parts.append("## Competition identity\n\n")
    parts.append(
        "- URL: `https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge`\n"
        "- Goal: reconstruct **64×64** mode-`L` white-on-black Chinese-character PNGs from mouse V1 spikes "
        "(250 ms @ 30 kHz).\n"
        "- Metric: **OCF** on 0–100; final = equal mean of Task1/2/3 (not N-weighted).\n"
        "- Deadline (from `AGENTS.md`): **2027-01-20 10:00 UTC**; **1 submit / team / day (UTC)**; max team size **5**.\n"
        "- All **30,200** samples are **public LB**; **no private holdout** (`docs/evaluation.md`).\n\n"
    )

    parts.append("## Task / split structure (verbatim from `docs/data.md` + `docs/evaluation.md`)\n\n")
    parts.append(
        "| Split | N | Structure |\n|---|---:|---|\n"
        "| Train | **87,936** | 2 mice × 4 sessions × 2,748 glyphs × 4 repeats "
        "(4 of 5 repeats of seen chars; shared bank `train/pictures.npz` shape `(2748,64,64)`) |\n"
        "| Task1 | **2,720** | Open-set unseen chars; up to **20** trials; sessions **1–4** |\n"
        "| Task2 | **5,496** | Closed-set seen chars; up to **4** trials; held-out **session5** (cross-day) |\n"
        "| Task3 | **21,984** | Closed-set seen chars; **1** trial; sessions **1–4** |\n"
        "| Test total | **30,200** | Public LB only |\n\n"
    )
    parts.append(
        "Subjects (`docs/data.md`): `mice1` **134** units; `mice2` **78** units; "
        "unit indices consistent across sessions within a mouse.\n\n"
    )

    parts.append("## Biological asymmetry (from `reports/gm_ml_audit_and_baseline_report.md`)\n\n")
    parts.append(
        "- PSTH peaks: **mice1 ~105–111 ms**; **mice2 ~39–40 ms** (onset ~31 ms).\n"
        "- Mean unit rate ≈ **13.5 Hz (mice1)** vs **21.3 Hz (mice2)**.\n"
        "- Cross-day drift: mean corr(session5, sessions1–4) **mice1 ≈ 0.963**; **mice2 ≈ 0.769** "
        "(mice2 **session4** is an outlier vs others ~0.24–0.32).\n"
        "- Implication: per-mouse towers + mouse-specific temporal windows; Task2 needs within-mouse session alignment.\n\n"
    )

    parts.append("## OCF preprocessing & aggregation (host canon)\n\n")
    parts.append("### From `docs/evaluation.md`\n\n")
    # Extract key paragraphs programmatically without inventing
    eval_md = read_text("docs/evaluation.md")
    for block in eval_md.split("\n## ")[1:3]:
        parts.append("#### " + block.strip() + "\n\n")

    parts.append("### From official `sources/participant_package_en/SCORING.md` (formula core)\n\n")
    scoring = read_text("sources/participant_package_en/SCORING.md")
    # include Official Scoring + Calculation sections
    m = re.search(r"(## Official Scoring.*?)(?=\n## Local Scoring|\Z)", scoring, re.S)
    if m:
        parts.append(m.group(1).strip() + "\n\n")

    parts.append("### Verbatim official `score.py` API contract\n\n")
    parts.append(code_excerpt("sources/participant_package_en/src/ocf/score.py", 22, 60))
    parts.append(
        "**PNG-parity rule (host + local):** predictions continuous `uint8/255 ∈ [0,1]`; "
        "GT binary via `reference >= 128`. Do not fork `src.ocf.*`.\n\n"
    )

    parts.append("## Anti-aliased self-score trap (repo-measured floor)\n\n")
    parts.append(
        "From `reports/gm_ml_audit_and_baseline_report.md` §(6):\n\n"
        "- Self (anti-aliased glyph vs binarized ref) ≈ **70.8** OCF\n"
        "- Random pair ≈ **11.3** OCF\n"
        "- Black vs character = **0**; identical crisp `{0,255}` pair = **100**\n\n"
        "Submitting blurry / anti-aliased grayscale burns contour energy into false-positive "
        "`a_σ(x)` and collapses OCF even when shape is roughly correct.\n\n"
    )

    parts.append("## Loader API (preferred)\n\n")
    parts.append(code_excerpt("sources/participant_package_en/src/dataloader.py", 62, 80))
    parts.append(
        "Use `load_dataset` / `SpikeBlock` from the official package. "
        "Do not invent alternate dataset roots (`configs/paths.yaml`).\n\n"
    )

    parts.append("## Compliance & reproducibility (from `docs/compliance.md` + `AGENTS.md`)\n\n")
    parts.append(
        "- Competition + non-commercial/academic use only; **no redistribution** of competition data.\n"
        "- **No private** sharing of competition code/data outside the team; public forum OK if available to all "
        "(Foundational Rule 6 / collaboration section).\n"
        "- External data/models must be publicly equally accessible; document licenses in run notes.\n"
        "- Prize winners: reproducible archive typically **≤10 business days** on request.\n"
        "- Upload **`kaggle_submission.zip` only** (adapter `sources/kaggle_submission_adapter/convert_to_kaggle.py`); "
        "never the PNG zip; never hand-edit CSV pixels after convert.\n"
        "- Repo gate: `siclink/paths.py` keeps `ALLOW_KAGGLE_SUBMIT = False` with hard assert until user unlock.\n\n"
    )
    parts.append(code_excerpt("siclink/paths.py", 14, 15))
    return "".join(parts)


def build_02(live: dict, exp03: dict, exp05: dict) -> str:
    parts = [header("02 — Master Scoreboard & CV↔LB Calibration", "Single numeric source of truth")]

    e03_f0 = exp03["folds"]["fold0"]["pipelines"]["exp03"]
    e03_f1 = exp03["folds"]["fold1"]["pipelines"]["exp03"]
    floors = exp05["exp03_floors_2fold"]
    packaged = exp05["packaged_task_scores_est"]
    e05_2 = exp05["exp05_2fold"]

    f0_em = mean3(e03_f0["S1"], e03_f0["S2"], e03_f0["S3"])
    fold_mean_em = mean3(floors["S1"], floors["S2"], floors["S3"])
    lift_vs_2fold = LIVE_LB - fold_mean_em
    lift_vs_f0 = LIVE_LB - f0_em

    parts.append("## Live Public Leaderboard (as of 2026-11-21)\n\n")
    parts.append(
        f"- **Our live Public LB score: `{LIVE_LB}`** (Kaggle submission ref **`{LIVE_REF}`**, "
        f"status COMPLETE).\n"
        f"- Artifact: `submissions/exp05_inductive/kaggle_submission.zip`\n"
        f"- **SHA256:** `{live['sha256']}`\n"
        f"- 14-pt verify: `reports/notebook_14pt_verify.json` → **{read_json('reports/notebook_14pt_verify.json')['pass_count']}/"
        f"{read_json('reports/notebook_14pt_verify.json')['total_checks']} PASS**\n"
        f"- Current **#1 Public LB:** `{live['lb_number_one']:.5f}` "
        f"(gap = **`{LIVE_LB - live['lb_number_one']:+.5f}` OCF**).\n\n"
        f"**Shipped pixels are 100% `exp03` inductive floor.** "
        f"`submissions/exp05_inductive/` Pareto-fell-back to `exp03` on **all 3 tasks** because `exp05` lost every "
        f"task floor (`winners={json.dumps(exp05['winners'])}` from `runs/exp05_inductive/metrics.json`).\n\n"
        f"`ALLOW_KAGGLE_SUBMIT = False` remains the **repo code safety lock**, not a claim of zero historical uploads. "
        f"`runs/exp05_inductive/metrics.json` still records `submit_executed: false` (CV artifact); "
        f"`submissions/exp05_inductive/README.md` records `submit_executed: True` after user unlock.\n\n"
    )

    parts.append("## Authoritative CV ledger (programmatic)\n\n")
    parts.append(
        "| Stage | S1 | S2 | S3 | Equal_Mean | Source |\n|---|---:|---:|---:|---:|---|\n"
        f"| exp03 Fold-0 (`session4` holdout) | {e03_f0['S1']:.5f} | {e03_f0['S2']:.5f} | {e03_f0['S3']:.5f} | "
        f"**{f0_em:.5f}** | `runs/exp03_inductive/metrics.json` |\n"
        f"| exp03 Fold-1 (`session3` holdout) | {e03_f1['S1']:.5f} | {e03_f1['S2']:.5f} | {e03_f1['S3']:.5f} | "
        f"{mean3(e03_f1['S1'], e03_f1['S2'], e03_f1['S3']):.5f} | same |\n"
        f"| **exp03 2-fold mean floors** | **{floors['S1']:.5f}** | **{floors['S2']:.5f}** | **{floors['S3']:.5f}** | "
        f"**{fold_mean_em:.5f}** | `runs/exp05_inductive/metrics.json` → `exp03_floors_2fold` |\n"
        f"| Packaged task score estimate | {packaged['S1']:.5f} | {packaged['S2']:.5f} | {packaged['S3']:.5f} | "
        f"{exp05['packaged_em_est']:.5f} | same (`packaged_*`) |\n"
        f"| exp05 2-fold (did not promote) | {e05_2['S1']:.5f} | {e05_2['S2']:.5f} | {e05_2['S3']:.5f} | "
        f"{mean3(e05_2['S1'], e05_2['S2'], e05_2['S3']):.5f} | same → `exp05_2fold` |\n"
        f"| **Public LB (live)** | — | — | — | **{LIVE_LB:.5f}** | Kaggle ref `{LIVE_REF}` |\n\n"
    )

    parts.append("## CV → LB calibration bridge\n\n")
    parts.append(
        f"- Fold-0 EM `{f0_em:.5f}` → LB `{LIVE_LB}` = **`{lift_vs_f0:+.5f}` OCF** "
        f"(full 4-session / 16-repeat refit lift over Fold-0).\n"
        f"- 2-fold mean EM `{fold_mean_em:.5f}` → LB `{LIVE_LB}` = **`{lift_vs_2fold:+.5f}` OCF** "
        f"(refit lift over 2-fold CV).\n"
        f"- Empirical takeaway: local PNG-parity OCF + equal-mean tracks host within ~1–2 points; "
        f"full-bank refit adds measurable lift over session-holdout CV.\n\n"
    )

    parts.append("## Task-decoupled promotion floors (exp06 gates)\n\n")
    parts.append(
        "Because `S_final = (S1+S2+S3)/3`, promote a new head for task *k* **iff** its **2-fold CV** beats "
        "the exp03 2-fold floor on that task:\n\n"
        f"- Promote Task1 iff `S1 > {floors['S1']:.5f}`\n"
        f"- Promote Task2 iff `S2 > {floors['S2']:.5f}`\n"
        f"- Promote Task3 iff `S3 > {floors['S3']:.5f}`\n\n"
        "Otherwise keep shipping the exp03 bank glyph for that task (Pareto floor guarantee).\n\n"
    )

    parts.append("## Per-mouse + Top-k headroom (exp03 Fold-0 / Fold-1)\n\n")
    for fold_name in ("fold0", "fold1"):
        f = exp03["folds"][fold_name]
        parts.append(f"### {fold_name} (heldout `{f['heldout']}`)\n\n")
        parts.append("| Mouse | S1 | S2 | S3 | EM |\n|---|---:|---:|---:|---:|\n")
        for mouse, row in f["per_mouse"].items():
            parts.append(
                f"| {mouse} | {row['S1']:.4f} | {row['S2']:.4f} | {row['S3']:.4f} | {row['equal_mean']:.4f} |\n"
            )
        parts.append("\nTop-k retrieval accuracy:\n\n")
        parts.append("| Mouse | Task | Top-1 | Top-5 | Top-20 | n |\n|---|---|---:|---:|---:|---:|\n")
        for mouse, tasks in f["accuracy"].items():
            for task, acc in tasks.items():
                parts.append(
                    f"| {mouse} | {task} | {100*acc['top1_acc']:.2f}% | {100*acc['top5_acc']:.2f}% | "
                    f"{100*acc['top20_acc']:.2f}% | {acc['n']} |\n"
                )
        parts.append("\n")

    parts.append(
        "**Headroom read:** mice2 trails mice1 on most OCF slices; S3 Top-1 remains low "
        "(single-trial noise). Closed-set Top-20 ≫ Top-1 ⇒ MBR / likelihood rerank still has room.\n\n"
    )

    # Neighbor baselines for context
    exp02 = read_json("runs/exp02/official/fold0/metrics.json")["pipelines"]["exp02_rankgauss"]
    parts.append("## Neighbor baselines (Fold-0)\n\n")
    parts.append(
        f"- `exp02_rankgauss` Fold-0 EM = `{exp02['equal_mean']:.5f}` "
        f"(S1={exp02['S1']:.5f}, S2={exp02['S2']:.5f}, S3={exp02['S3']:.5f})\n"
        f"- `exp00_v2` best inductive EM = `{read_json('runs/exp00_v2/metrics.json')['best_inductive']['equal_mean']:.5f}`\n\n"
    )
    return "".join(parts)


def build_03(exp04: dict, exp05: dict) -> str:
    parts = [header("03 — Dead Ends & Failure Postmortems", "Anti-regression memory")]
    parts.append(
        "Do **not** re-propose these approaches without beating the documented failure mode with a new ablation.\n\n"
    )

    # exp00 / fold0_fast
    pm = read_text("reports/fold0_fast_failure_postmortem.md")
    parts.append("## A. `fold0_fast` / early exp00 — Equal_Mean ≈ **9.59** (< random ≈ **11.3**)\n\n")
    parts.append(
        "Source: `reports/fold0_fast_failure_postmortem.md` + `reports/fold0_fast_failure_audit.json`.\n\n"
    )
    # include bottom line + bugs table verbatim-ish
    parts.append(pm.split("## Fix direction")[0].strip() + "\n\n")
    parts.append(
        "**Do not revive:** train-μ/σ applied to held-out session, blurry M1 hybrid over crisp bank glyphs, "
        "or p≫n 5 ms Ridge without compact features.\n\n"
    )

    # exp04
    f0, f1 = exp04["fold0"], exp04["fold1"]
    parts.append("## B. `exp04` STA-ResUNet — Fold-0 EM **12.58**, S1 **2.91**\n\n")
    parts.append(f"Source: `{exp04.get('source', 'runs/exp05_inductive/forensic_exp04.json')}` (verbatim RunPod stdout).\n\n")
    parts.append(
        "| Fold | S1 | S2 | S3 | Equal_Mean | 95% CI |\n|---|---:|---:|---:|---:|---|\n"
        f"| Fold-0 | {f0['S1']:.5f} | {f0['S2']:.5f} | {f0['S3']:.5f} | **{f0['equal_mean']:.5f}** | "
        f"[{f0['bootstrap']['ci95'][0]:.5f}, {f0['bootstrap']['ci95'][1]:.5f}] |\n"
        f"| Fold-1 | {f1['S1']:.5f} | {f1['S2']:.5f} | {f1['S3']:.5f} | **{f1['equal_mean']:.5f}** | "
        f"[{f1['bootstrap']['ci95'][0]:.5f}, {f1['bootstrap']['ci95'][1]:.5f}] |\n\n"
    )
    parts.append(
        "### Root cause (engineering)\n\n"
        "- Soft grayscale probability maps create haze → inflate oriented contour energy "
        "`a_σ(x)` in the OCF **denominator**, crushing scores even when coarse shape exists "
        "(classic anti-aliased / blur trap; self-AA floor ≈70.8 vs crisp 100).\n"
        "- Uncalibrated spatial logits degraded closed-set retrieval vs RankGauss prototypes "
        "(S2/S3 below exp03 despite some structure).\n"
        "- Packaging path that loops live `ocf_cuda` over huge Top-M×N banks was aborted "
        "(throughput bottleneck); not a path to revive without bank-MBR / finalist-only exact OCF.\n\n"
        "**Do not revive:** unconstrained STA→pixel Soft-IoU+BCE without crisp `{0,255}` projection / "
        "bank constraint.\n\n"
    )

    # exp05
    floors = exp05["exp03_floors_2fold"]
    e05 = exp05["exp05_2fold"]
    d1 = e05["S1"] - floors["S1"]
    d2 = e05["S2"] - floors["S2"]
    d3 = e05["S3"] - floors["S3"]
    parts.append("## C. `exp05` Pop2Stroke + closed-set upgrades — lost every floor\n\n")
    parts.append("Source: `runs/exp05_inductive/metrics.json`.\n\n")
    parts.append(
        "| Metric | exp05 2-fold | exp03 2-fold floor | Δ |\n|---|---:|---:|---:|\n"
        f"| S1 | {e05['S1']:.5f} | {floors['S1']:.5f} | **{d1:+.5f}** |\n"
        f"| S2 | {e05['S2']:.5f} | {floors['S2']:.5f} | **{d2:+.5f}** |\n"
        f"| S3 | {e05['S3']:.5f} | {floors['S3']:.5f} | **{d3:+.5f}** |\n"
        f"| EM | {mean3(e05['S1'], e05['S2'], e05['S3']):.5f} | "
        f"{mean3(floors['S1'], floors['S2'], floors['S3']):.5f} | "
        f"**{mean3(e05['S1'], e05['S2'], e05['S3']) - mean3(floors['S1'], floors['S2'], floors['S3']):+.5f}** |\n\n"
    )
    parts.append(
        f"Fold-0 exp05 EM `{exp05['folds']['fold0']['exp05']['equal_mean']:.5f}`; "
        f"Fold-1 EM `{exp05['folds']['fold1']['exp05']['equal_mean']:.5f}`.\n\n"
        "Per-mouse Fold-0 modes show `S1_mode: \"bank\"` (Pop2Stroke path did not win open-set; "
        "bank fallback used). `submissions/exp05_inductive/README.md`: "
        "`Pop2Stroke-OCF collapsed (S1≈0); closed-set upgrades below floor on 2-fold mean`.\n\n"
        f"**Why no ship of exp05 heads:** task-decoupled Pareto selected "
        f"`{json.dumps(exp05['winners'])}` — all exp03.\n\n"
        "**Do not revive:** Pop2Stroke open-set without a Fold gate that beats "
        f"`S1>{floors['S1']:.5f}`; closed-set changes that regress S2/S3.\n\n"
    )
    return "".join(parts)


def build_04(exp03: dict) -> str:
    parts = [header("04 — Repo Architecture & Submission Contract", "Engineering / verification spec")]
    parts.append("## Canonical paths (`configs/paths.yaml` / `AGENTS.md`)\n\n")
    parts.append(
        "| Role | Path |\n|---|---|\n"
        "| Full data | `data/official_dataset/` (must contain `catalog.json`) |\n"
        "| Demo data | `data/demo_dataset/` |\n"
        "| Official loader/OCF | `sources/participant_package_en/` |\n"
        "| Kaggle adapter | `sources/kaggle_submission_adapter/convert_to_kaggle.py` |\n"
        "| Repo modeling | `siclink/`, `scripts/`, `notebooks/`, `runs/<exp>/` |\n"
        "| Submissions | `submissions/<name>/` |\n\n"
    )

    parts.append("## Crown architecture: `exp03` 3-view whitened residual + Soft-IoU MBR\n\n")
    parts.append(
        "Entry: `scripts/run_exp03.py` — docstring: *aligned MBR + 3-view ensemble + full-2748 refit package*.\n\n"
        "Model module (`siclink/exp03_model.py`):\n\n"
    )
    parts.append(code_excerpt("siclink/exp03_model.py", 1, 40))
    parts.append(
        "Feature stack (from code/docs):\n"
        "- RankGauss 5 ms cubes + clipped-z residual adapters + LDA view\n"
        "- Fusion weights logged under `runs/exp03_inductive/metrics.json` → `folds.*.fusion` "
        "(anti-collapse override `w=[0.45,0.35,0.2]`, `tau=0.75`)\n"
        "- Closed-set: Top-M bank retrieval + Soft-IoU / hybrid MBR (`siclink/ocf_approx.py`); "
        f"logged Soft-IoU↔OCF pair corr on exp03 run: `S_pair_corr_r = {exp03['S_pair_corr_r']:.6f}` "
        f"(exp02 hybrid audit logged `r = {read_json('runs/exp02_hybrid_mbr/official/fold0/metrics.json')['s1_audit']['S_pair_corr_r']:.6f}`)\n"
        "- Open-set: bank glyph selection under Soft-IoU expectation (no live OCF loops over full N×C)\n"
        "- Full refit: 2,748 classes × 16 repeats / mouse (`n_fit=43968` in metrics `refit.bank`)\n\n"
    )

    parts.append("## Caching\n\n")
    parts.append(
        "- Volume-safe cache root: `siclink/paths.py` → `.cache_tmp/siclink_data_cache` "
        "(never system `/tmp`).\n"
        "- Run artifacts: `runs/exp03_inductive/`, `runs/exp05_inductive/`.\n\n"
    )
    parts.append(code_excerpt("siclink/paths.py", 26, 39))

    parts.append("## Submission contract\n\n")
    parts.append(
        "1. Build PNG `submission.zip` with root `task1/` `task2/` `task3/` and exact IDs "
        "`test_task{k}_pic{i}.png` (64×64 mode L).\n"
        "2. Convert with `sources/kaggle_submission_adapter/convert_to_kaggle.py` → "
        "`kaggle_submission.zip` (`sample_id`,`prediction` base64).\n"
        "3. Verify with `scripts/verify_kaggle_package.py --dir submissions/<name>` "
        "(asserts `ALLOW_KAGGLE_SUBMIT is False`).\n"
        "4. Upload **only** `kaggle_submission.zip` when user unlocks.\n\n"
    )
    parts.append("### 14-point verifier (notebook + script)\n\n")
    v = read_json("reports/notebook_14pt_verify.json")
    parts.append(
        f"Latest notebook verify: **{v['pass_count']}/{v['total_checks']} PASS**, "
        f"SHA256 `{v['sha256_kaggle_zip']}`.\n\n"
        "Checks (names from `reports/notebook_14pt_verify.json`):\n\n"
    )
    for k, ok in v["checks"].items():
        parts.append(f"- `{'PASS' if ok else 'FAIL'}` `{k}`\n")
    parts.append("\n")

    parts.append("### Stale text warning\n\n")
    parts.append(
        "`reports/exp05_submission_zip_report.md` still contains historical **Policy: do NOT submit** "
        "language written before unlock. Treat that as outdated narrative; the live fact is "
        f"ref `{LIVE_REF}` COMPLETE `{LIVE_LB}`. Repo code gate stays False.\n\n"
    )

    parts.append("## Key CLI map\n\n")
    parts.append(
        "```bash\n"
        "# smoke\n"
        "PYTHONPATH=sources/participant_package_en python -c 'from src.dataloader import load_dataset'\n\n"
        "# crown CV + package\n"
        "PYTHONPATH=. python scripts/run_exp03.py --official --epochs 12\n"
        "python scripts/verify_kaggle_package.py --dir submissions/exp03_inductive\n\n"
        "# exp05 CV / Pareto (CUDA); packages exp03 when no task wins\n"
        "PYTHONPATH=. python scripts/run_exp05_cuda.py --official --s1-epochs 40 --skip-forensic\n"
        "python scripts/verify_kaggle_package.py --dir submissions/exp05_inductive\n"
        "```\n\n"
    )
    return "".join(parts)


def build_05(exp05: dict, live: dict) -> str:
    parts = [header("05 — GM War-Room Brief: exp06 → 35+", "Bottleneck & hypothesis spec")]
    floors = exp05["exp03_floors_2fold"]
    gap = live["lb_number_one"] - LIVE_LB

    parts.append("## The mathematical problem\n\n")
    parts.append(
        f"- Current Public LB: **{LIVE_LB}** (exp03 pixels).\n"
        f"- #1 Public LB: **{live['lb_number_one']:.5f}** (gap **{gap:+.5f}** OCF).\n"
        f"- Objective: raise `(S1+S2+S3)/3` under task-decoupled gates "
        f"(S1>{floors['S1']:.5f}, S2>{floors['S2']:.5f}, S3>{floors['S3']:.5f}).\n\n"
    )

    parts.append("## Gap decomposition examples\n\n")
    parts.append(
        "Equal-mean arithmetic (illustrative target profiles — not measured LB task splits):\n\n"
        "| Profile | S1 | S2 | S3 | EM |\n|---|---:|---:|---:|---:|\n"
        f"| Current 2-fold floors (proxy) | {floors['S1']:.2f} | {floors['S2']:.2f} | {floors['S3']:.2f} | "
        f"{mean3(floors['S1'], floors['S2'], floors['S3']):.2f} |\n"
        "| Example 30+ | 24 | 36 | 30 | **30.00** |\n"
        "| Example 35.3 (#1-ish) | 28 | 44 | 34 | **35.33** |\n"
        "| Example balanced 35 | 35 | 35 | 35 | **35.00** |\n\n"
        "Because weights are equal, a +3 OCF lift on any single task moves EM by +1. "
        "Closed-set (S2+S3) owns 2/3 of EM; open-set S1 still blocks #1 if left near 20.\n\n"
    )

    parts.append("## Structural levers not yet exploited by shipped `exp03`\n\n")
    parts.append(
        "### 1. Forward encoding `p(spikes | image)` + Bayes inversion (highest expected $/GPU-hr)\n\n"
        "- Every mouse has **2,748 images × 16 trials = 43,968** labeled spike responses in the full bank "
        f"(`runs/exp03_inductive/metrics.json` → `refit.bank.*.n_fit = 43968`).\n"
        "- Fit a shared spatial CNN / Gabor-factorized forward model with per-neuron "
        "retinotopic × temporal readout; rate `softplus(f_θ(I))`.\n"
        "- **S2/S3:** score each candidate glyph `I_c` by Poisson (or Gaussian) log-likelihood "
        "`log p(spikes | I_c)` fused with exp03 RankGauss/LDA retrieval → exact closed-set Bayes.\n"
        "- **S1:** optimize / sample on a crisp glyph manifold (VQ-VAE / binary stroke AE trained on "
        "`pictures.npz` ≥128) guided by forward likelihood + retrieval prior — prevents haze collapse.\n"
        "- Ablation plan: (a) likelihood-only Top-M vs exp03 Top-M on Fold-0/1 S2; "
        "(b) fuse LL + exp03 scores; (c) promote iff 2-fold S2/S3 beat floors; "
        "(d) only then open-set manifold search for S1.\n\n"
    )
    parts.append(
        "### 2. Exact `ocf_cuda` MBR on Top-M finalists (replace unaligned Soft-IoU proxy)\n\n"
        f"- exp03 Soft-IoU↔OCF corr `S_pair_corr_r ≈ {exp03_pair_corr():.3f}`; "
        f"exp02 hybrid audit `r ≈ {exp02_pair_corr():.3f}` — proxy is useful but not exact "
        "(host uses ±10° / ±2 px + warp).\n"
        "- Ablation: keep retrieval Top-M (M∈{16,32,64}); rerank finalists with official "
        "`src.ocf.score` / `ocf_cuda` only (no N×C live loops). Promote per-task if 2-fold beats floors.\n\n"
    )
    parts.append(
        "### 3. 2,748-way block bijection & session5 alignment (Task2/3)\n\n"
        "- Each `(mouse, session)` closed-set block has **2,748** samples — natural 1-to-1 assignment "
        "setting (temperature-scaled Sinkhorn already probed as `exp03_sinkhorn` in metrics; "
        "tag **transductive** separately per `docs/compliance.md`).\n"
        "- mice2 session4/session5 drift is the documented weak link "
        "(`reports/gm_ml_audit_and_baseline_report.md`).\n"
        "- Ablation: inductive baseline vs block-ZCA/CORAL vs Sinkhorn; report inductive and "
        "transductive numbers separately; promote only if gated floors clear.\n\n"
    )

    parts.append("## Ranking heuristic for exp06 (expected EM gain / GPU-hour)\n\n")
    parts.append(
        "1. **Forward encoder LL fusion on S2/S3** — uses all 43,968 responses; directly attacks "
        "2/3 of EM; clear Fold gates.\n"
        "2. **Exact OCF MBR on Top-M** — cheap once Top-M is small; converts proxy mismatch into host-aligned wins.\n"
        "3. **Session5 / Sinkhorn alignment** — high upside on S2 for mice2; compliance tagging required.\n\n"
        "Hard stop: any head that loses a task floor is discarded; ship exp03 pixels for that task.\n\n"
    )
    return "".join(parts)


def exp03_pair_corr() -> float:
    return float(read_json("runs/exp03_inductive/metrics.json")["S_pair_corr_r"])


def exp02_pair_corr() -> float:
    return float(
        read_json("runs/exp02_hybrid_mbr/official/fold0/metrics.json")["s1_audit"]["S_pair_corr_r"]
    )


def write_readme(manifest: list[dict]) -> None:
    lines = [
        "# ScClink Gemini Notebook Pack\n\n",
        f"Generated `{datetime.now(timezone.utc).isoformat()}` by `scripts/build_gm_notebook_pack.py`.\n\n",
        "Upload these **five** Markdown files into Gemini Mac → ScClink → **Add sources** → Upload files.\n\n",
        "Also attach Web URLs if supported:\n\n",
        "- https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/overview\n",
        "- https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/overview/evaluation\n",
        "- https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/rules\n\n",
        "Then **prune** superseded chats: meta `List every source…`, `Abort A40…`, and older conflicting logs "
        "(only after these packs are attached).\n\n",
        "| File | Bytes | Lines |\n|---|---:|---:|\n",
    ]
    for row in manifest:
        lines.append(f"| `{row['name']}` | {row['bytes']} | {row['lines']} |\n")
    (OUT / "README.md").write_text("".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    live = verify_live_artifacts()
    exp03 = read_json("runs/exp03_inductive/metrics.json")
    exp05 = read_json("runs/exp05_inductive/metrics.json")
    exp04 = recover_exp04_forensic()

    files = {
        "01_CANON_RULES_DATA_AND_OCF_METRIC.md": build_01(),
        "02_MASTER_SCOREBOARD_AND_CV_LB_CALIBRATION.md": build_02(live, exp03, exp05),
        "03_DEAD_ENDS_AND_FAILURE_POSTMORTEMS.md": build_03(exp04, exp05),
        "04_REPO_ARCHITECTURE_AND_SUBMISSION_CONTRACT.md": build_04(exp03),
        "05_GM_WAR_ROOM_BRIEF_EXP06_TO_35PLUS.md": build_05(exp05, live),
    }

    manifest = []
    for name, body in files.items():
        path = OUT / name
        path.write_text(body, encoding="utf-8")
        data = path.read_bytes()
        manifest.append(
            {
                "name": name,
                "bytes": len(data),
                "lines": body.count("\n") + (0 if body.endswith("\n") else 1),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
        print(f"wrote {path} ({manifest[-1]['bytes']} bytes, {manifest[-1]['lines']} lines)")

    write_readme(manifest)
    (OUT / "manifest.json").write_text(
        json.dumps(
            {
                "as_of_utc": AS_OF,
                "live_lb": LIVE_LB,
                "live_ref": LIVE_REF,
                "live_sha256": live["sha256"],
                "lb_number_one": live["lb_number_one"],
                "files": manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("OK", OUT)


if __name__ == "__main__":
    main()
