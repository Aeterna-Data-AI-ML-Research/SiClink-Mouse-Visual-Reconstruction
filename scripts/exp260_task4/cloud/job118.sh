# EXP262, first half of the next drawing (one machine, about 20 min): predictions of the broad practice set and the new kinds with the full models (sent back in 300 directions), then both open tests at the same time:
#   fullgpu.py  corrected model error, yes or no (343 check characters per mouse)       broadgpu.py nk=1  new kinds, yes or no (held-out families).      Training recordings and open pictures only.
python -c 'import scipy, PIL' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
if [ ! -f $L/predicted.txt ]; then
  (python -u predict.py poolbd _bdG g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2 && python $X/project300.py _bdG _bdG3) & A=$!
  python -u predict.py poolnk _nkG g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2 && python $X/project300.py _nkG _nkG3 && python -u predict.py poolnk _nk u1,u2,u3,u4 0 whole 2>&1 | tail -n 2
  wait $A; ls $L/e_mice1_6_bdG3.npz $L/e_mice2_6_bdG3.npz $L/e_mice1_6_nkG3.npz $L/e_mice2_6_nkG3.npz > $L/predicted.txt || { rm -f $L/predicted.txt; echo "PREDICTIONS FAILED"; exit 2; }
fi
echo "predictions done $(date +%H:%M)"
for m in mice1 mice2; do
  FULLDIR=$X/full python -u $X/full/fullgpu.py $m > $L/full_$m.log 2>&1 &
  python -u $X/broadgpu.py $m each=24 steps=60 n=16 seed=1 nk=1 > $L/broadnk_$m.log 2>&1 &
done; wait
grep -h "official" $L/full_mice?.log | cut -c1-230; tail -n 12 $L/broadnk_mice1.log | cut -c1-330; tail -n 12 $L/broadnk_mice2.log | cut -c1-330
echo finished
