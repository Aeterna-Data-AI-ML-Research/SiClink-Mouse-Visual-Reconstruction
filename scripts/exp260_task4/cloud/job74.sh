# EXP262: wide practice set with corrected weights WITHOUT the extra evidence (yn), against xw of job69: does the evidence still help? 16 repeats, parts 1 and 2
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
export A=$(cat $L/all_weights.txt)
one() { set -- $1; m=$1; k=$2; n=$3; shift 3; python mbr.py $m _Z${k}V poolv $A best rec=7 rep=16 oof=oofz bad=bad$k full=1 fresh=10 lr=.4 steps=120 n=16 prior=1 out=_$n$k "$@" > $L/draw7_$n${k}_$m.log 2>&1 && cp $X/d_${m}_6_bestx_$n$k.npz $L/r7_$n${k}_$m.npz; echo "$n $k $m done"; grep -h "Error" $L/draw7_$n${k}_$m.log; }
export -f one
for k in 1 2; do echo "mice1 $k yn temp=3"; echo "mice2 $k yn temp=2.5"; done | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
