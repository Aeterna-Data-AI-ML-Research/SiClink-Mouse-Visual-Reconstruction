#!/usr/bin/env bash
# EXP84 Mac ↔ RunPod sync via AWS S3 (casmi26-compute).
# Usage: exp84_s3_sync.sh <cmd> [ROOT] [TGZ]
set -euo pipefail
BUCKET="${EXP84_S3_BUCKET:-s3://casmi26-compute/siclink/exp84}"
REGION="${AWS_REGION:-us-east-1}"

CMD="${1:-upload}"
shift || true
ROOT="${1:-}"
TGZ="${2:-}"

# Resolve repo root
if [[ -z "$ROOT" ]]; then
  ROOT="$(cd "$(dirname "$0")/.." && pwd)"
fi
CACHE_STAGE="$ROOT/.cache_tmp/exp84_s3"
mkdir -p "$CACHE_STAGE"
if [[ -z "$TGZ" ]]; then
  TGZ="$CACHE_STAGE/exp84.tgz"
fi

upload() {
  aws s3 cp "$TGZ" "$BUCKET/exp84.tgz" --region "$REGION"
  aws s3 cp "$ROOT/scripts/run_exp84_v3.py" "$BUCKET/run_exp84_v3.py" --region "$REGION" || true
  aws s3 cp "$ROOT/scripts/run_exp84_forward_v1_twin.py" "$BUCKET/run_exp84_forward_v1_twin.py" --region "$REGION" || true
  aws s3 sync "$ROOT/runs/exp84_forward_v1_twin/" "$BUCKET/results/" --region "$REGION" \
    --exclude '*' --include 'REPORT*' --include 'preflight.json' --include 'protocol.json' --include 'model*.pt' || true
  echo "uploaded → $BUCKET/"
  aws s3 ls "$BUCKET/" --region "$REGION"
}

presign_get() {
  aws s3 presign "$BUCKET/exp84.tgz" --region "$REGION" --expires-in "${1:-7200}"
}

presign_put() {
  # Presigned PUT for result upload from pod (no long-lived keys on GPU).
  local key="${1:-results/REPORT_v3.json}"
  aws s3 presign "$BUCKET/$key" --region "$REGION" --expires-in "${2:-7200}"
}

pod_pull() {
  local url="${PRESIGN_URL:?set PRESIGN_URL}"
  mkdir -p /workspace/siclink "$CACHE_STAGE"
  curl -L --fail --retry 3 -o "$CACHE_STAGE/exp84.tgz" "$url"
  tar -xzf "$CACHE_STAGE/exp84.tgz" -C /workspace/siclink
  if [[ -n "${PRESIGN_SCRIPT_URL:-}" ]]; then
    curl -L --fail -o /workspace/siclink/scripts/run_exp84_v3.py "$PRESIGN_SCRIPT_URL"
  fi
  echo "extracted to /workspace/siclink"
}

pod_push_results() {
  local out=/workspace/siclink/runs/exp84_forward_v1_twin
  if [[ -n "${PRESIGN_PUT_URL:-}" ]]; then
    curl -X PUT -H "Content-Type: application/json" --data-binary @"$out/REPORT_v3.json" "$PRESIGN_PUT_URL"
  else
    aws s3 cp "$out/REPORT_v3.json" "$BUCKET/results/REPORT_v3.json" --region "$REGION"
    aws s3 cp "$out/REPORT_v3.md" "$BUCKET/results/REPORT_v3.md" --region "$REGION" || true
  fi
}

case "$CMD" in
  upload) upload ;;
  presign|presign_get) presign_get "${1:-7200}" ;;
  presign_put) shift || true; presign_put "$@" ;;
  pod_pull) pod_pull ;;
  pod_push) pod_push_results ;;
  *) echo "usage: $0 {upload|presign_get|presign_put|pod_pull|pod_push} [ROOT] [TGZ]"; exit 2 ;;
esac
