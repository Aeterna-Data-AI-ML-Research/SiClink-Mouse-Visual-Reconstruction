# EXP262: the three rounds of belief tests, one process at a time (24 GB card, shared with one drawing job)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for b in 8 10 9; do for m in mice2 mice1; do python -u belief$b.py $m > $L/belief${b}_$m.log 2>&1; echo "belief$b $m"; grep -v "common slope\|part . done\|features of" $L/belief${b}_$m.log | cut -c1-420; done; done
echo finished
