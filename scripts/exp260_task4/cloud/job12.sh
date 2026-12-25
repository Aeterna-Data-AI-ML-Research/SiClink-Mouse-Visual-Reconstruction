# EXP260: longer training and more directions with real responses, fair test (oof=1, rep=5)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; X=/tmp/siclink260; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 L X
while pgrep -f '[b]ash job10.sh' > /dev/null; do sleep 2; done
dr() { set -- $1; m=$1; k=$2; t=$3; shift 3; python -u dec2.py $m 6 enc=_AO images=poolo tag=_$t kinds=$k oof=1 rep=5 "$@" > $L/dec2_${m}_$t.log 2>&1; cp $X/d_${m}_6_$t.* $L/; grep "kept out\|Error" $L/dec2_${m}_$t.log; }
export -f dr
O=1,1,1,.5,0,0,0,0,0,0; F=1,1,.4,.1,0,0,0,0,0,0
printf '%s\n' "mice1 $O v0 steps=8000 real=.3" "mice2 $O v0 steps=8000 real=.3" "mice1 $O v1 steps=3000 real=.3 M=500" "mice2 $O v1 steps=3000 real=.3 M=500" "mice1 $F v2 steps=3000 real=.3" "mice2 $F v2 steps=3000 real=.3" | xargs -P 2 -I{} bash -c 'dr "{}"'
