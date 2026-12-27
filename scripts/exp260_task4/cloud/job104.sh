# EXP262: weight of the rare characters (kind 45) in the complete final practice set: 3 times and a third of another font character's (r1 = the same). Rest as job103.sh.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
one() { set -- $1; m=$1; o=$2; t=$3; w=$4; shift 4; python mbr.py $m _XR poolxr $(cat $L/w_n3.txt),$w best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 rep=5 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done $(date +%H:%M)"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log | cut -c1-200; }
export -f one
printf '%s\n' "mice1 r3 2.5 3" "mice2 r3 1.5 3" "mice1 r03 2.5 .3" "mice2 r03 1.5 .3" | xargs -P 1 -I{} bash -c 'one "{}"'
echo finished
