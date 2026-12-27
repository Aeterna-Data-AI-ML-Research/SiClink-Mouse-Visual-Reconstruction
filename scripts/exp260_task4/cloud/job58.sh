# EXP262: does the NUMBER of simple signs matter? 400,000 random strokes and 240,000 composed signs with the same total weight as the 14,000 and 20,000 before (job57 'all'). Simulated responses to the same shapes as in job57. No test recordings here.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python ../exp262_new/bigpool.py 400000 240000 cores=13 || exit 1
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
python -u predict.py bigpool _big u1,u2,u3,u4 0 whole 2>&1 | tail -n 6
python ../exp262_new/widepool2.py pool _famb _fam,_fam2,_fam3 _V > $L/all_weights.txt 2> $L/all_names.txt || { tail -n 3 $L/all_names.txt; exit 1; }
python ../exp262_new/widepool3.py $(cat $L/all_weights.txt) _V _big _B > $L/big_weights.txt || exit 1; W=$(cat $L/big_weights.txt); echo $W; export W
one() { set -- $1; m=$1; n=$2; K=$3; t=$4; r=$5; python mbr.py $m _B poolb $K best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t rep=$r sim=80 simk=1,2,3,12,13,30,31,32,33 out=_$n > $L/draw9_${n}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n.npz $L/v_${n}_$m.npz; echo "$n $m done"; grep -h Error $L/draw9_${n}_$m.log; }
export -f one
printf '%s\n' "mice1 big20 $W 3.5 20" "mice2 big20 $W 2 20" "mice1 big5 $W 2.5 5" "mice2 big5 $W 1.5 5" | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
