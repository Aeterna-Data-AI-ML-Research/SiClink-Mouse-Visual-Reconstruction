#!/usr/bin/env bash
# EXP85 v2 — separate checkpointed stage subprocesses (macOS spawn-safe).
set -euo pipefail
export COPYFILE_DISABLE=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
VENV="${SICLINK_VENV:-/Users/mz/.cache/siclink-exp85-venv}"
PY="${VENV}/bin/python"
if [[ ! -x "$PY" ]]; then
  echo "Missing venv python: $PY" >&2
  exit 1
fi

mkdir -p runs/exp85_v4_audit/{stage1,stage2,stage3} .cache_tmp/exp85_stage{1,2,3}

echo "[exp85] Stage1…"
"$PY" scripts/run_exp85_stage1_audit.py 2>&1 | tee runs/exp85_v4_audit/stage1_run.log

echo "[exp85] Stage2 (conditional)…"
"$PY" scripts/run_exp85_stage2_mice2.py 2>&1 | tee runs/exp85_v4_audit/stage2_run.log

echo "[exp85] Stage3…"
"$PY" scripts/run_exp85_stage3_t2t3.py 2>&1 | tee runs/exp85_v4_audit/stage3_run.log

echo "[exp85] Stage4 scoreboard…"
"$PY" scripts/run_exp85_stage4_scoreboard.py 2>&1 | tee runs/exp85_v4_audit/stage4_run.log

echo "[exp85] ALL STAGES COMPLETE — STOP (ALLOW_KAGGLE_SUBMIT=False)"
