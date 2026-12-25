# EXP260: drawing networks with honest errors (oof=1), made for 5 repeats like the check characters: smaller and larger practice set, measured errors instead of Gaussian ones, more steps
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; X=/tmp/siclink260; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 L X
dr() { set -- $1; m=$1; k=$2; t=$3; shift 3; python -u dec2.py $m 6 enc=_AX images=poolx tag=_$t kinds=$k oof=1 rep=5 "$@" > $L/dec2_${m}_$t.log 2>&1; cp $X/d_${m}_6_$t.* $L/; grep "kept out\|Error" $L/dec2_${m}_$t.log; }
export -f dr
O=1,1,1,.5,0,0,0,0,0,0; N=1,1,1,.5,.5,.7,.5,.3,0,0
printf '%s\n' "mice1 $O y0 steps=3000" "mice2 $O y0 steps=3000" "mice1 $N y1 steps=3000" "mice2 $N y1 steps=3000" "mice1 $O y2 steps=3000 boot=.7" "mice2 $O y2 steps=3000 boot=.7" | xargs -P 2 -I{} bash -c 'dr "{}"'
