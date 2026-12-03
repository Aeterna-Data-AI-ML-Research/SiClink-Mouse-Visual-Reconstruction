#!/bin/bash
set -euo pipefail
export SICLINK_ROOT=/workspace/siclink_exp100
export PYTHONPATH=/workspace/siclink_exp100
export ALLOW_KAGGLE_SUBMIT=False
export MPLBACKEND=Agg
export COPYFILE_DISABLE=1
cd /workspace/siclink_exp100
mkdir -p runs/exp100_sttwin5 .cache_tmp/exp100_sttwin5

cleanup() {
  ec=$?
  echo "[trap] ec=$ec" >&2
  if [ -f /workspace/siclink_exp100/runs/exp100_sttwin5/REPORT_exp100_sttwin5.json ]; then
    rm -rf /workspace/siclink_exp100/data/official_dataset /workspace/siclink_exp100/data || true
    echo YES > /workspace/siclink_exp100/runs/exp100_sttwin5/WIPED.flag
  else
    echo NO > /workspace/siclink_exp100/runs/exp100_sttwin5/WIPED.flag
  fi
  exit $ec
}
trap cleanup EXIT
timeout --signal=TERM 3600 python -u scripts/run_exp100_sttwin5.py
