# job119.sh for mouse 1 alone. EXP262, second half of the next drawing: the 600 real shapes from the belief states_r2 (made on the Mac), setting o; both mice at the same time. As job113.sh; the Task 4 test recordings themselves are not here (te = zeros).
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
for m in mice1; do
 ( ST=f2+best; [ $m = mice2 ] && ST=f2+best+draw7+draw8
   python -u mbr.py $m _AB pool 1,1,1,.5,0,0,0,0,0,0 $ST temp=3.5 steps=300 n=16 lr=.4 full=1 fresh=10 rep=20 oof=oofg states=r2 test=1 out=_o > $L/final_o_$m.log 2>&1 && cp $X/final_${m}_o.npz $L/ && echo "$m drawn $(date +%H:%M)" || echo "$m FAILED"
   tail -n 1 $L/final_o_$m.log | cut -c1-300 ) &
done; wait
echo finished
