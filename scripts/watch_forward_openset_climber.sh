#!/bin/bash
# Auto-resume forward climber until promote/summary exists. Does NOT kill a live run.
set -u
ROOT="/Volumes/pics/kaggle/SiClink/Untitled"
OUT="$ROOT/runs/forward_openset_climber"
PY="/Users/mz/.venvs/siclink/bin/python"
LOG="$OUT/watchdog.log"
cd "$ROOT" || exit 1
mkdir -p "$OUT/ckpt"
export COPYFILE_DISABLE=1 MPLBACKEND=Agg PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT"
export SICLINK_PYTHON="$PY"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0

echo "[$(date '+%F %T')] watchdog start" >>"$LOG"
while true; do
  if [[ -f "$OUT/promote.json" && -f "$OUT/summary.json" ]]; then
    echo "[$(date '+%F %T')] DONE promote+summary present — exit" >>"$LOG"
    exit 0
  fi
  if pgrep -f 'scripts/run_forward_openset_climber.py' >/dev/null; then
    sleep 60
    continue
  fi
  echo "[$(date '+%F %T')] climber dead — relaunch" >>"$LOG"
  printf '\n===== WATCHDOG RELAUNCH %s =====\n' "$(date '+%F %T')" >>"$OUT/nohup.out"
  caffeinate -dimsu env COPYFILE_DISABLE=1 MPLBACKEND=Agg \
    PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH="$ROOT" \
    SICLINK_PYTHON="$PY" PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 \
    "$PY" -u scripts/run_forward_openset_climber.py >>"$OUT/nohup.out" 2>&1 &
  sleep 90
done
