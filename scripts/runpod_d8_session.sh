#!/usr/bin/env bash
# RunPod D8 session: rsync-ready, resume-safe 2-fold, EXIT trap (sync + wipe data + terminate).
# Usage on pod: bash scripts/runpod_d8_session.sh
# Env: POD_ID (required for terminate), MAC_SYNC_CMD optional, MAX_HOURS=3
set -euo pipefail

ROOT="${SICLINK_ROOT:-/workspace/siclink}"
OUT="${D8_OUT:-$ROOT/runs/d8_pooled_2fold}"
POD_ID="${POD_ID:-}"
MAX_HOURS="${MAX_HOURS:-3}"
MAX_SECS=$((MAX_HOURS * 3600))
ALLOW_KAGGLE_SUBMIT=False
export SICLINK_ROOT="$ROOT" D8_OUT="$OUT" PYTHONUNBUFFERED=1 COPYFILE_DISABLE=1 MPLBACKEND=Agg

mkdir -p "$OUT" "$ROOT/runs/campaign_submit_2026-11-27"
START_TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)
echo "[$(date -u +%H:%M:%S)] D8 session start pod=${POD_ID:-unknown} max_h=$MAX_HOURS" | tee -a "$OUT/session.log"

cleanup() {
  local ec=$?
  echo "[$(date -u +%H:%M:%S)] EXIT trap ec=$ec — sync artifacts, wipe data, terminate" | tee -a "$OUT/session.log"
  # Prefer artifacts over data
  if [[ -n "${MAC_SYNC_CMD:-}" ]]; then
    bash -c "$MAC_SYNC_CMD" || true
  fi
  # Wipe competition data on pod (anti-waste / compliance)
  if [[ -d "$ROOT/data" ]]; then
    rm -rf "$ROOT/data/official_dataset" "$ROOT/data/demo_dataset" 2>/dev/null || true
  fi
  if [[ -n "$POD_ID" ]] && command -v runpodctl >/dev/null 2>&1; then
    runpodctl remove pod "$POD_ID" || true
  elif [[ -n "$POD_ID" ]] && [[ -n "${RUNPOD_API_KEY:-}" ]]; then
    curl -sS -X DELETE "https://api.runpod.io/v2/pods/${POD_ID}" \
      -H "Authorization: Bearer ${RUNPOD_API_KEY}" || true
  else
    echo "WARN: no POD_ID/API for terminate — terminate manually" | tee -a "$OUT/session.log"
  fi
  exit "$ec"
}
trap cleanup EXIT

# Hard wall-clock via timeout if available
CMD=(python3 -u "$ROOT/scripts/run_d8_pooled_2fold_resumeable.py")
if command -v timeout >/dev/null 2>&1; then
  timeout --signal=TERM --kill-after=60 "${MAX_SECS}" "${CMD[@]}"
else
  "${CMD[@]}"
fi

echo "[$(date -u +%H:%M:%S)] D8 complete; summary=$(test -f "$OUT/summary.json" && echo yes || echo no)" | tee -a "$OUT/session.log"
