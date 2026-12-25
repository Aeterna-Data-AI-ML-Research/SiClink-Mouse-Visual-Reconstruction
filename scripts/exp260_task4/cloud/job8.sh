# EXP260: measured responses of known characters as part of the training examples
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; X=/tmp/siclink260; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 L X
while pgrep -f '[b]ash job7.sh' > /dev/null; do sleep 2; done
dr() { set -- $1; m=$1; k=$2; t=$3; shift 3; python -u dec2.py $m 6 enc=_AO images=poolo tag=_$t kinds=$k oof=1 rep=5 "$@" > $L/dec2_${m}_$t.log 2>&1; cp $X/d_${m}_6_$t.* $L/; grep "kept out\|Error" $L/dec2_${m}_$t.log; }
[ -f $X/e_mice2_6_AO.npz ] || python slim.py
export -f dr
O=1,1,1,.5,0,0,0,0,0,0
printf '%s\n' "mice1 $O z0 steps=3000 real=.25" "mice2 $O z0 steps=3000 real=.25" "mice1 $O z1 steps=3000 real=.6" "mice2 $O z1 steps=3000 real=.6" | xargs -P 2 -I{} bash -c 'dr "{}"'
