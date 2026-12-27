# EXP264, Task 3: all networks score the unknown trials again (no training): real mouse 2, real mouse 1, rehearsal of mouse 1. Files from t3nets.sh. Results argap_*W_*.npz in out/.
cd /workspace/siclink/t3nets/scripts/exp256_order_v2 || exit 1; export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PY=python; python -c 'import scipy' 2> /dev/null || python -m pip install -q --break-system-packages scipy
bash refill2.sh real 2 & bash refill2.sh real 1 & wait; bash refill2.sh reh 1
cp ../../runs/exp256_order_v2/argap_*W_mice?.npz ../../runs/exp256_order_v2/refill_*W_mice?.log /workspace/siclink/out/ && echo "$(ls /workspace/siclink/out/argap_*W_*.npz | wc -l) of 20 score files"
