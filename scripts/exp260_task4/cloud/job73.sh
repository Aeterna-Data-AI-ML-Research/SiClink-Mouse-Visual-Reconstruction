# EXP262: the runs of job71 / job72 that did not fit into the graphics memory side by side, one after the other (13 GB each)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
one() { set -- $1; m=$1; n=$2; o=$3; t=$4; shift 4; python mbr.py $m _XB poolxb $(cat $L/w_$n.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 out=_$o "$@" > $L/draw15_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done"; } || echo "$o $m FAILED"; grep -h Error $L/draw15_${o}_$m.log; }
export -f one
Q="rep=20 sim=80 simk=1,2,5,6 only=20"
printf '%s\n' "mice1 z1 z1 2.5 rep=5" "mice1 z2 z2 2.5 rep=5" "mice2 z2 z2 1.5 rep=5" "mice1 z3 z3 2.5 rep=5" "mice2 z3 z3 1.5 rep=5" "mice1 z1 s1 3.5 $Q" "mice1 z2 s2 3.5 $Q" "mice1 z3 s3 3.5 $Q" "mice2 z1 s1 2 $Q" "mice2 z2 s2 2 $Q" "mice2 z3 s3 2 $Q" | xargs -P 1 -I{} bash -c 'one "{}"'
echo finished
