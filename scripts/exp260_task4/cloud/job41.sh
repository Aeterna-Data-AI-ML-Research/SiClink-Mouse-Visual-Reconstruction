# EXP262: variants of the regression evidence (belief11.py) on all characters
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in mice2 mice1; do python -u belief11.py $m > $L/belief11_$m.log 2>&1; grep -v "common slope\|regression from\| part " $L/belief11_$m.log | cut -c1-230 | head -n 45; done
echo finished
