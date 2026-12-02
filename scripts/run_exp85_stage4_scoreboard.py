#!/usr/bin/env python3
"""EXP85 Stage 4 — Real Codex read-only audit ONLY (no silent local PASS). STOP.

ALLOW_KAGGLE_SUBMIT=False. No packaging / full refit.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("COPYFILE_DISABLE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from siclink.paths import ALLOW_KAGGLE_SUBMIT, find_repo_root

assert ALLOW_KAGGLE_SUBMIT is False

REPO = find_repo_root()
OUT = REPO / "runs" / "exp85_v4_audit"
S1 = OUT / "stage1" / "REPORT_stage1.json"
S2 = OUT / "stage2" / "REPORT_stage2.json"
S3 = OUT / "stage3" / "REPORT_stage3.json"
Q3 = OUT / "stage3" / "QUARANTINE.json"
V4 = REPO / "runs" / "exp84_forward_v1_twin" / "REPORT_v4.json"
CHAMPION = REPO / "runs" / "autoresearch" / "CHAMPION.json"
AUDIT_MD = OUT / "codex_review.md"
S1_PY = REPO / "scripts" / "run_exp85_stage1_audit.py"
S2_PY = REPO / "scripts" / "run_exp85_stage2_mice2.py"


def loadj(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def fmt_arm_row(r: dict) -> str:
    return (
        f"{r.get('arm','?'):22s} m1={r.get('mice1_ocf', float('nan')):6.3f} "
        f"m2={r.get('mice2_ocf', float('nan')):6.3f} mean={r.get('mean_ocf', float('nan')):6.3f} "
        f"Δ={r.get('delta_mean', float('nan')):+.3f} z={r.get('paired_z_glyph', float('nan')):5.2f}"
    )


def find_codex() -> str | None:
    for c in ("codex", "/Users/mz/.nvm/versions/node/v22.23.2/bin/codex"):
        try:
            subprocess.run([c, "--version"], capture_output=True, check=False, timeout=10)
            return c
        except Exception:
            continue
    return None


def run_codex_audit() -> dict:
    """Real `codex exec --sandbox read-only` only. Never silent-pass via local audit."""
    prompt = f"""You are auditing EXP85_v2_FIX. Read these files ONLY (read-only sandbox):
- {S1_PY}
- {S2_PY}
- {S1}
- {S2}
- {Q3}
- {S3} (if present; treat as quarantined)

Verify in CODE + JSON and return a concise verdict:

(a) rel_power=0.5 restored; v4_exact reproduction vs REPORT_v4 targets (f0≈52.549 / +2.336, f4≈60.782 / +1.898, f5≈60.134 / +1.853); rel not all-ones.
(b) Arm_B_iso / Arm_B_opt vs Control_A_temp_only attribution on f0/f4/f5 (twin ≠ temperature).
(c) Stage2: q_gids=unseen[local] vs cand_gids=unseen; corr(L84_m2,L79_m2)>=0.50; standalone Top-1 mice2 >=10%; mice1 frozen parity.
(d) Stage3 quarantined as INVALID_LEAKED_QUARANTINED → T2/T3 Δ contribution = 0.0.
(e) Readiness for n=2,748 Task-1 full refit (say NO unless Stage1 bankable and Stage2 KEEP with gates).

Output format EXACTLY:
VERDICT: PASS | PASS_WITH_FIXES | FAIL
- bullet findings (max 10)
ALLOW_KAGGLE_SUBMIT=False. Do not suggest packaging or Kaggle upload.
"""
    meta = {
        "codex_ran_real": False,
        "codex_rc": None,
        "codex_wall_s": None,
        "codex_bin": None,
        "stdout": "",
        "stderr": "",
        "status": "CODEX_FAILED_OR_TIMEOUT",
        "text": "",
    }
    codex = find_codex()
    if codex is None:
        meta["text"] = (
            "CODEX_FAILED_OR_TIMEOUT\n"
            "VERDICT: FAIL\n"
            "- codex binary not found; refused silent _local_audit fallback\n"
        )
        meta["stderr"] = "codex not found on PATH"
        return meta

    meta["codex_bin"] = codex
    t0 = time.time()
    try:
        proc = subprocess.run(
            [codex, "exec", "--sandbox", "read-only", prompt],
            cwd=str(REPO),
            capture_output=True,
            text=True,
            timeout=300,
        )
        meta["codex_wall_s"] = time.time() - t0
        meta["codex_rc"] = int(proc.returncode)
        meta["stdout"] = proc.stdout or ""
        meta["stderr"] = proc.stderr or ""
        if proc.returncode != 0:
            meta["codex_ran_real"] = True
            meta["status"] = "CODEX_FAILED_OR_TIMEOUT"
            meta["text"] = (
                "CODEX_FAILED_OR_TIMEOUT\n"
                f"codex_rc={proc.returncode} codex_wall_s={meta['codex_wall_s']:.1f}\n"
                f"stderr:\n{meta['stderr'][-4000:]}\n"
                f"stdout:\n{meta['stdout'][-4000:]}\n"
            )
            return meta
        meta["codex_ran_real"] = True
        meta["status"] = "OK"
        meta["text"] = (meta["stdout"] or "").strip() or (
            "CODEX_FAILED_OR_TIMEOUT\nempty stdout after rc=0\n" + (meta["stderr"] or "")
        )
        if not (meta["stdout"] or "").strip():
            meta["status"] = "CODEX_FAILED_OR_TIMEOUT"
        return meta
    except subprocess.TimeoutExpired as e:
        meta["codex_wall_s"] = time.time() - t0
        meta["codex_rc"] = -1
        meta["codex_ran_real"] = True
        meta["status"] = "CODEX_FAILED_OR_TIMEOUT"
        meta["stderr"] = f"timeout after 300s: {e}"
        meta["text"] = (
            "CODEX_FAILED_OR_TIMEOUT\n"
            f"codex_rc=-1 codex_wall_s={meta['codex_wall_s']:.1f}\n"
            f"stderr: {meta['stderr']}\n"
        )
        return meta
    except Exception as e:
        meta["codex_wall_s"] = time.time() - t0
        meta["codex_rc"] = -2
        meta["codex_ran_real"] = False
        meta["status"] = "CODEX_FAILED_OR_TIMEOUT"
        meta["stderr"] = str(e)
        meta["text"] = f"CODEX_FAILED_OR_TIMEOUT\nexception: {e}\n"
        return meta


def executive_table(s1, s2, s3, v4, champ, codex_meta) -> str:
    lines = [
        "# EXP85 v2 FIX Executive Scoreboard",
        "",
        "`ALLOW_KAGGLE_SUBMIT=False` · STOP after this table",
        "",
        "## Stage 1 — T1 Attribution",
        "",
    ]
    if not s1:
        lines.append("_Stage1 report missing_")
    else:
        for fold in ("T1_f0", "T1_f4", "T1_f5"):
            lines.append(f"### {fold}")
            for r in s1.get("table") or []:
                if r.get("task") == fold:
                    lines.append(f"- `{fmt_arm_row(r)}`")
        attr = s1.get("attribution_f0") or {}
        lines += [
            "",
            f"- rel: `{s1.get('reliability')}`",
            f"- v4_exact_parity: `{s1.get('v4_exact_parity')}`",
            f"- Δ_temp={attr.get('Delta_temp')} · Δ_twin_pure={attr.get('Delta_twin_pure')} · "
            f"Δ_vs_temp={attr.get('Delta_vs_temp')} (z={attr.get('Delta_vs_temp_z_glyph')})",
            f"- Stage2 trigger: `{s1.get('stage2_trigger')}`",
        ]
        pub = ((s1.get("rscale_split_half") or {}).get("public") or {}).get("mice") or {}
        for m, info in pub.items():
            lines.append(
                f"- public {m} v4_twin_only_split_half="
                f"`{info.get('v4_twin_only_split_half_argmax_agree')}` "
                f"exp79_public_L79=`{info.get('exp79_public_L79')}`"
            )

    lines += ["", "## Stage 2 — v5_mice2 FIX", ""]
    if not s2:
        lines.append("_not run / missing_")
    else:
        lines.append(f"- verdict=`{s2.get('verdict')}` anti=`{s2.get('anti_scramble')}`")
        lines.append(f"- f0=`{s2.get('f0')}` gate=`{s2.get('f0_gate')}`")

    lines += ["", "## Stage 3 — QUARANTINED", ""]
    q = loadj(Q3)
    if q:
        lines.append(f"- `{q.get('verdict')}` contrib_T2T3=`{q.get('lb_delta_contribution')}`")
        lines.append(f"- causes: `{q.get('root_causes')}`")
    else:
        lines.append("_QUARANTINE.json missing_")
    if s3:
        lines.append(f"- REPORT_stage3.verdict=`{s3.get('verdict')}` (must be INVALID_LEAKED_QUARANTINED)")

    champ_em = None
    if champ:
        champ_em = (champ.get("floors") or {}).get("equal_mean") or champ.get("equal_mean_2fold")
    lines += [
        "",
        "## Codex (real only)",
        f"- codex_ran_real=`{codex_meta.get('codex_ran_real')}` rc=`{codex_meta.get('codex_rc')}` "
        f"wall_s=`{codex_meta.get('codex_wall_s')}` status=`{codex_meta.get('status')}`",
        "",
        "## Dual comparator / release gate",
        f"- vs CHAMPION equal_mean≈`{champ_em}` — need Δ≥+0.30 & z≥2.5 before n=2748 refit",
        "- T2/T3 LB Δ = 0.0 (quarantined)",
        "",
        "## Codex text",
        "```",
        (codex_meta.get("text") or "")[:4000],
        "```",
    ]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s1, s2, s3 = loadj(S1), loadj(S2), loadj(S3)
    v4, champ = loadj(V4), loadj(CHAMPION)

    print("[exp85/s4] real codex audit (no silent fallback)…", flush=True)
    codex_meta = run_codex_audit()
    AUDIT_MD.write_text(codex_meta["text"])
    print(codex_meta["text"][:2000], flush=True)

    board = executive_table(s1, s2, s3, v4, champ, codex_meta)
    verdict = "CODEX_FAILED_OR_TIMEOUT"
    for line in (codex_meta.get("text") or "").splitlines():
        if line.strip().startswith("VERDICT:"):
            verdict = line.strip()
            break
        if "CODEX_FAILED_OR_TIMEOUT" in line:
            verdict = "CODEX_FAILED_OR_TIMEOUT"
    board += (
        f"\n\n**Final: {verdict}** · wall_s4={time.time()-t0:.0f}s · "
        f"codex_ran_real={codex_meta.get('codex_ran_real')} · STOP\n"
    )
    (OUT / "EXEC_SCOREBOARD.md").write_text(board)
    (OUT / "EXEC_SCOREBOARD.json").write_text(
        json.dumps(
            {
                "ALLOW_KAGGLE_SUBMIT": False,
                "stage1": bool(s1),
                "stage2": bool(s2),
                "stage3_quarantined": True,
                "codex_ran_real": codex_meta.get("codex_ran_real"),
                "codex_rc": codex_meta.get("codex_rc"),
                "codex_wall_s": codex_meta.get("codex_wall_s"),
                "codex_status": codex_meta.get("status"),
                "codex_verdict_line": verdict,
                "audit_path": str(AUDIT_MD),
                "lb_delta_t2t3": 0.0,
            },
            indent=2,
            default=float,
        )
    )
    print(board, flush=True)
    print("[exp85/s4] STOP", flush=True)


if __name__ == "__main__":
    main()
