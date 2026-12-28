# EXP262: belief at two temperatures at once (mixt=) on the wide set with corrected weights: 343 real check characters (5 repeats) and simulated shapes (20 repeats), compared with pall5 / pall20 of job65
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
while ps -eo args | grep -q "[j]ob65.sh"; do sleep 3; done
export A=$(cat $L/all_weights.txt)
one() { set -- $1; m=$1; n=$2; t=$3; r=$4; shift 4; python mbr.py $m _V poolv $A best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t rep=$r prior=1 out=_$n "$@" > $L/draw14_${n}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n.npz $L/v_${n}_$m.npz; echo "$n $m done"; grep -h Error $L/draw14_${n}_$m.log; }
export -f one
Q="sim=80 simk=1,2,3,12,13,30,31,32,33 only=20 mixt=.5,1.6"
printf '%s\n' "mice1 m5 2.5 5 mixt=.5,1.6" "mice2 m5 1.5 5 mixt=.5,1.6" "mice1 m20 3.5 20 $Q" "mice2 m20 2 20 $Q" | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
