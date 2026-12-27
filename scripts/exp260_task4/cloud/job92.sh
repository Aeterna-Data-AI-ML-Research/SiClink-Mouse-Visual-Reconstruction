# EXP262: predicted responses to halves of TRAINING characters put together in new pairs (halves3.py, six variants, about 1.6 million images). Training pictures and training recordings only; no test recordings here.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
pip list 2> /dev/null | grep -qi "^scipy " || pip install -q scipy > /dev/null 2>&1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
[ -s $X/hv_index.npz ] || python -u halves3.py make || exit 1
cp $X/hv_index.npz $L/
n=$(ls $X/hv_?.npz | wc -l)
for k in $(seq 0 $((n - 1))); do
  [ -s $L/hvP_mice2_$k.npy ] && continue
  t0=$(date +%s)
  python -u predict.py hv_$k _hv u1,u2,u3,u4 0 whole 2>&1 | tail -n 3
  python -u halves3.py project $k || exit 1
  rm -f $X/e_mice?_6_hv.npz
  echo "file $k of $n done in $(( $(date +%s) - t0 )) s"
done
echo finished
