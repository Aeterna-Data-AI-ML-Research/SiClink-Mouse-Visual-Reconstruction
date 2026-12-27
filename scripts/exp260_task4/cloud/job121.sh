# EXP264: the rest of job120 for mouse 2 (its fifth network ran out of graphics memory next to the Task 4 tests); starts when enough memory is free, finished networks are skipped
cd /workspace/siclink/t3nets/scripts/exp256_order_v2 || exit 1; export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PY=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for k in 1 2 3 4 5 6; do
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 13500 ]; do sleep 5; done
  bash refill2.sh real 2 && break; sleep 20
done
cp ../../runs/exp256_order_v2/argap_*W_mice?.npz ../../runs/exp256_order_v2/refill_*W_mice?.log /workspace/siclink/out/; ls /workspace/siclink/out/argap_R*W_mice2.npz | wc -l
