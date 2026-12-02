#!/usr/bin/env bash
# EXP84 RunPod entry: train/eval Task1 then sync + terminate. Max wall ~45m.
set -euo pipefail
POD_ID="${RUNPOD_POD_ID:-2441fl0pq11th0}"
ROOT="${SICLINK_ROOT:-/workspace/siclink}"
OUT="$ROOT/runs/exp84_forward_v1_twin"
MAC_SYNC_HINT="${MAC_SYNC_HINT:-}"

cleanup() {
  ec=$?
  echo "[trap] exit=$ec — wipe data + terminate pod $POD_ID" >&2
  rm -rf "$ROOT/data/official_dataset" "$ROOT/data/demo_dataset" || true
  if command -v runpodctl >/dev/null 2>&1; then
    runpodctl remove pod "$POD_ID" || true
  else
    # REST fallback if API key present
    if [[ -n "${RUNPOD_API_KEY:-}" ]]; then
      curl -sS -X DELETE "https://rest.runpod.io/v1/pods/${POD_ID}" \
        -H "Authorization: Bearer ${RUNPOD_API_KEY}" || true
    fi
  fi
  exit $ec
}
trap cleanup EXIT

mkdir -p "$ROOT"
cd "$ROOT"
export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export COPYFILE_DISABLE=1

# deps
pip install -q numpy scipy scikit-learn pillow tqdm pyyaml 2>/dev/null || true
# torch already in image

timeout 45m python -u scripts/run_exp84_forward_v1_twin.py 2>&1 | tee "$OUT/runpod.log"
echo "[done] REPORT at $OUT/REPORT.json"
