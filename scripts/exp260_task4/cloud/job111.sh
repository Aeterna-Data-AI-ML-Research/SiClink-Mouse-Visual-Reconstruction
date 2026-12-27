# EXP262: four starting drawings instead of one (likeliest image + three drawn from the belief), with the rare characters (r1). Official OCF on the 343 check characters.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
one() { set -- $1; m=$1; o=$2; t=$3; w=$4; st=$5; python mbr.py $m _XR poolxr $(cat $L/w_n3.txt),$w $st oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 rep=5 out=_$o > $L/draw16_${o}_$m.log 2>&1 && { ls $X/d_${m}_6_*_$o.npz; cp $X/d_${m}_6_*_$o.npz $L/v_${o}_$m.npz; echo "$o $m done $(date +%H:%M)"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log | cut -c1-200; }
export -f one
printf '%s\n' "mice2 s4 1.5 1 best+draw1+draw2+draw3" "mice1 s4 2.5 1 best+draw1+draw2+draw3" | xargs -P 1 -I{} bash -c 'one "{}"'
echo finished
