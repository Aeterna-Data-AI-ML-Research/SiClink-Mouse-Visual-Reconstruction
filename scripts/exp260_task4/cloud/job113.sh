# EXP262: next final drawing of the 600 real shapes, setting m: belief with the rare characters (states_r1, made on the Mac), four starting drawings. As job85.sh; the Task 4 test recordings themselves are not here (te = zeros).
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
for m in ${1:-mice2 mice1}; do
  ST=f2+best; [ $m = mice2 ] && ST=f2+best+draw7+draw8      # four starts gained +.77 +- .38 for mouse 2, +.04 +- .40 for mouse 1
  python -u mbr.py $m _AB pool 1,1,1,.5,0,0,0,0,0,0 $ST temp=3.5 steps=300 n=16 lr=.4 full=1 fresh=10 rep=20 oof=oofg states=r1 test=1 out=_m > $L/final_m_$m.log 2>&1 && cp $X/final_${m}_m.npz $L/ && echo "$m drawn $(date +%H:%M)" || echo "$m FAILED"
  tail -n 1 $L/final_m_$m.log | cut -c1-300
done
echo finished
