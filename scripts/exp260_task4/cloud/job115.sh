# EXP262, broad practice set: (1) predictions of the full models for the broad set and the three new kinds, sent back in 300 directions; (2) do the new kinds help on top (families held out, broadgpu.py nk=1)? Training recordings and open pictures only.
python -c 'import scipy, PIL' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
python -u predict.py poolbd _bdG g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2 && python $X/project300.py _bdG _bdG3 &
A=$!
python -u predict.py poolnk _nkG g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2 && python $X/project300.py _nkG _nkG3 && python -u predict.py poolnk _nk u1,u2,u3,u4 0 whole 2>&1 | tail -n 2
wait $A; echo "predictions done $(date +%H:%M)"
for m in mice1 mice2; do python -u $X/broadgpu.py $m each=${1:-24} steps=60 n=16 seed=1 nk=1 > $L/broadnk_$m.log 2>&1 & done; wait
tail -n 20 $L/broadnk_mice1.log | cut -c1-330; tail -n 20 $L/broadnk_mice2.log | cut -c1-330
echo finished
