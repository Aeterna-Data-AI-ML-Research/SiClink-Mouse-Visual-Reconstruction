#!/usr/bin/env bash
# Run ONE job on the Mac with hard resource caps and a memory watchdog.
# Usage: scripts/mac_guard.sh <logfile> <cmd...>
# - nice 15, OMP/MKL/VECLIB/torch threads = 4
# - logs free-RAM %, job RSS and MPS (GPU) memory every 30 s to <logfile>.mem
# - kills the job if system free memory (memory_pressure) drops under MIN_FREE_PCT (default 20)
set -u
LOG="$1"; shift
MIN_FREE_PCT="${MIN_FREE_PCT:-20}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.5}"
# low watermark defaults to 1.4 and must not exceed the high one, or MPS refuses to allocate
export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.4}"
mkdir -p "$(dirname "$LOG")"
set -m  # job gets its own process group (pgid == PID), so the watchdog never kills this shell
nice -n 15 "$@" >"$LOG" 2>&1 &
PID=$!
echo "started pid $PID: $*" | tee -a "$LOG.mem"
while kill -0 "$PID" 2>/dev/null; do
  FREE=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/{gsub("%","",$2);print $2}')
  PIDS=$(pgrep -g "$PID" | paste -sd, -); RSS=$(ps -o rss= -p "${PIDS:-$PID}" 2>/dev/null | awk '{s+=$1}END{printf "%.0f", s/1024}')
  LOAD=$(sysctl -n vm.loadavg | awk '{print $2}')
  echo "$(date '+%H:%M:%S') free=${FREE:-?}% rss_group=${RSS:-?}MB load1=${LOAD}" >> "$LOG.mem"
  if [ -n "${FREE:-}" ] && [ "$FREE" -lt "$MIN_FREE_PCT" ]; then
    echo "$(date '+%H:%M:%S') ABORT: free ${FREE}% < ${MIN_FREE_PCT}%, killing job group" | tee -a "$LOG.mem" "$LOG"
    pkill -TERM -g "$PID" 2>/dev/null || kill -TERM "$PID"
    sleep 10; pkill -KILL -g "$PID" 2>/dev/null
    exit 99
  fi
  sleep 30
done
wait "$PID"; RC=$?
echo "$(date '+%H:%M:%S') exit $RC" | tee -a "$LOG.mem"
exit $RC
