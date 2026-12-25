# EXP260: 300,000 more practice images against the 61,000 (both without halves of the check characters), same model of the responses, same number of steps; and more directions, wider choice of steps
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; X=/tmp/siclink260; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 L X
[ -f $X/poolx.npz ] || python -u pool2.py; cp $X/show.npy $L/
[ -f $X/e_mice2_6_AX.npz ] || python -u predict.py poolx _AX s7,a1,a2,a3
dr() { set -- $1; t=$3; m=$1; k=$2; shift 3; python -u dec2.py $m 6 enc=_AX images=poolx tag=_$t pool=5 kinds=$k "$@" > $L/dec2_${m}_$t.log 2>&1; cp $X/d_${m}_6_$t.* $L/; grep "kept out\|Error" $L/dec2_${m}_$t.log; python held.py $m $t; }
export -f dr
O=1,1,1,.5,0,0,0,0,0,0; N=1,1,1,.5,.5,.7,.5,.3,0,0
printf '%s\n' "mice1 $O x0 steps=4000" "mice2 $O x0 steps=4000" "mice1 $N x1 steps=4000" "mice2 $N x1 steps=4000" "mice1 $N x2 steps=8000 M=500" "mice2 $N x2 steps=8000 M=500" | xargs -P 3 -I{} bash -c 'dr "{}"'
