#!/usr/bin/env bash
# EXP99 RunPod entry: ST-TwinV5 CUDA track. MAX_WALL=3600; trap wipes data + terminates pod.
set -euo pipefail
POD_ID="${RUNPOD_POD_ID:-1d0eurbn6c1k6p}"
ROOT="${SICLINK_ROOT:-/workspace/siclink_exp99}"
OUT="$ROOT/runs/exp99_gm"
CACHE="$ROOT/.cache_tmp/exp99_gm"
MAX_WALL_SEC="${MAX_WALL_SEC:-3600}"
MAC_HOST="${MAC_HOST:-}"
MAC_PATH="${MAC_PATH:-}"

cleanup() {
  ec=$?
  echo "[trap] exit=$ec — rsync artifacts, wipe data, terminate pod $POD_ID" >&2
  mkdir -p "$OUT" "$CACHE" || true
  if [[ -n "${MAC_HOST}" && -n "${MAC_PATH}" ]]; then
    rsync -az --timeout=120 "$OUT/" "${MAC_HOST}:${MAC_PATH}/runs/exp99_gm/" || true
    rsync -az --timeout=120 "$CACHE/" "${MAC_HOST}:${MAC_PATH}/.cache_tmp/exp99_gm/" || true
  fi
  # Always wipe competition data on the pod
  rm -rf "$ROOT/data/official_dataset" "$ROOT/data/demo_dataset" "$ROOT/data" || true
  # Terminate (never leave stopped storage)
  if command -v runpodctl >/dev/null 2>&1; then
    runpodctl remove pod "$POD_ID" || true
  elif [[ -n "${RUNPOD_API_KEY:-}" ]]; then
    curl -sS -X DELETE "https://api.runpod.io/v2/pods/${POD_ID}" \
      -H "Authorization: Bearer ${RUNPOD_API_KEY}" || true
  else
    echo "[trap] WARN: no runpodctl/API key — cannot terminate from inside; Mac must delete-pod $POD_ID" >&2
  fi
  exit $ec
}
trap cleanup EXIT

export PYTHONUNBUFFERED=1 MPLBACKEND=Agg COPYFILE_DISABLE=1
export SICLINK_ROOT="$ROOT"
export ALLOW_KAGGLE_SUBMIT=False
cd "$ROOT"
mkdir -p "$OUT" "$CACHE"

pip install -q numpy scipy scikit-learn pillow tqdm pyyaml joblib lightgbm 2>/dev/null || \
  pip install -q numpy scipy scikit-learn pillow tqdm pyyaml joblib

# Assert no kaggle creds
if [[ -f /root/.kaggle/kaggle.json ]] || [[ -f "$HOME/.kaggle/kaggle.json" ]]; then
  echo "REFUSING: kaggle.json present on pod" >&2
  exit 2
fi

timeout --signal=TERM "${MAX_WALL_SEC}" python -u scripts/run_exp99_gm.py 2>&1 | tee "$OUT/runpod.log"
echo "[done] REPORT at $OUT/REPORT_exp99.json"
