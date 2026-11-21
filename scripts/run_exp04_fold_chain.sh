#!/usr/bin/env bash
# Fold-0 → Fold-1 → package. Crash-safe resume (skips finished stages). NO kaggle submit.
# Invoke as: nohup bash scripts/run_exp04_fold_chain.sh >> /tmp/exp04_pipeline.log 2>&1 &
set -euo pipefail
cd /workspace/siclink
export PYTHONPATH=/workspace/siclink:/workspace/siclink/sources/participant_package_en
export PYTHONUNBUFFERED=1
mkdir -p runs/exp04_cuda_prod runs/exp04_cuda/fold0 runs/exp04_cuda/fold1 .cache_tmp/exp04

# single-instance lock
LOCK=/tmp/exp04_fold_chain.lock
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "ALREADY_RUNNING (lock $LOCK); exit"
  exit 0
fi

fold_done() {
  local f="$1"
  python - "$f" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    raise SystemExit(1)
m = json.loads(p.read_text())
em = (m.get("exp04_spatial") or {}).get("equal_mean")
ok = em is not None and "mice1" in m.get("mice", {}) and "mice2" in m.get("mice", {})
raise SystemExit(0 if ok else 1)
PY
}

echo "RESUME_CHECK_TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)"

if fold_done runs/exp04_cuda/fold0/metrics.json; then
  echo "=== Fold0 SKIP (metrics present) ==="
else
  echo "=== Fold0 ==="
  python scripts/train_exp04_cuda.py --official --fold 0 --epochs 10 --bs 256 --max-s2 2408 --max-s3 2408 \
    2>&1 | tee -a runs/exp04_cuda_prod/exp04_fold0.log
  echo "FOLD0_DONE_TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi

if fold_done runs/exp04_cuda/fold1/metrics.json; then
  echo "=== Fold1 SKIP (metrics present) ==="
else
  echo "=== Fold1 ==="
  python scripts/train_exp04_cuda.py --official --fold 1 --epochs 6 --bs 256 --max-s2 1200 --max-s3 1200 \
    2>&1 | tee -a runs/exp04_cuda_prod/exp04_fold1.log
  echo "FOLD1_DONE_TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
fi

if [[ -f submissions/exp04_cuda_prod/kaggle_submission.zip ]] && [[ -f runs/exp04_cuda_prod/package_meta.json ]]; then
  echo "=== Package SKIP (kaggle_submission.zip present) ==="
else
  echo "=== Package ==="
  python scripts/package_exp04_winner.py 2>&1 | tee -a runs/exp04_cuda_prod/package.log
fi

echo "PIPELINE_DONE"
echo "END_TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
