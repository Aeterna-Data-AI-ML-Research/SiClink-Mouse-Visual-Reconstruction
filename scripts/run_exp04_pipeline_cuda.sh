#!/usr/bin/env bash
# Orchestrate Phase2–4 on RunPod A40. NO kaggle submit.
set -euo pipefail
cd /workspace/siclink
export PYTHONPATH=/workspace/siclink:/workspace/siclink/sources/participant_package_en
export COPYFILE_DISABLE=1
export PYTHONUNBUFFERED=1
mkdir -p runs/exp04_cuda_prod reports .cache_tmp

echo "=== wait for OCF bank ==="
for i in $(seq 1 120); do
  if [[ -f .cache_tmp/exact_cuda_ocf_bank.npz ]]; then
    echo "bank ready"
    break
  fi
  if ! pgrep -f verify_ocf_cuda_parity.py >/dev/null 2>&1; then
    echo "bank process exited; checking file"
    [[ -f .cache_tmp/exact_cuda_ocf_bank.npz ]] && break
    echo "rebuilding bank top_k=32"
    python scripts/verify_ocf_cuda_parity.py --official --n-pairs 256 --build-bank --top-k 32 | tee /tmp/ocf_bank.log
    break
  fi
  echo "waiting bank... ($i)"
  sleep 15
done

echo "=== Phase2: example DDPM Fold-0 K1 vs K8 ==="
python scripts/audit_example_ddpm_fold0.py --epochs 3 --bs 256 --max-s2 800 --max-s3 800 --k 8 \
  2>&1 | tee runs/exp04_cuda_prod/ddpm_fold0.log

echo "=== Phase3: exp04 STA-ResUNet Fold-0 ==="
python scripts/train_exp04_cuda.py --official --fold 0 --epochs 10 --bs 256 --max-s2 2408 --max-s3 2408 \
  2>&1 | tee runs/exp04_cuda_prod/exp04_fold0.log

echo "=== Phase3b: exp04 Fold-1 sanity ==="
python scripts/train_exp04_cuda.py --official --fold 1 --epochs 6 --bs 256 --max-s2 1200 --max-s3 1200 \
  2>&1 | tee runs/exp04_cuda_prod/exp04_fold1.log

echo "=== select + package via Python helper ==="
python scripts/package_exp04_winner.py 2>&1 | tee runs/exp04_cuda_prod/package.log

echo "PIPELINE_DONE"
