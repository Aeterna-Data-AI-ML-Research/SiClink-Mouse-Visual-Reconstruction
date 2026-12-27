# EXP264: the last two networks of the mouse 1 rehearsal (they ran out of graphics memory in job120); after job121, finished networks are skipped
cd /workspace/siclink/t3nets/scripts/exp256_order_v2 || exit 1; export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PY=python PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "[b]ash job121.sh" > /dev/null; do sleep 5; done
for k in 1 2 3 4; do bash refill2.sh reh 1 && break; sleep 20; done
cp ../../runs/exp256_order_v2/argap_*W_mice?.npz ../../runs/exp256_order_v2/refill_*W_mice?.log /workspace/siclink/out/; ls /workspace/siclink/out/argap_*W_mice?.npz | wc -l
