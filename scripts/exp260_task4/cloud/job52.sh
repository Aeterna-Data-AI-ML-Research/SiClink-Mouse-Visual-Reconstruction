# EXP262: training targets and small shifts for the matching network, parts 0 and 1, judged by the stand-in (belief13.py) with regression .1
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True L
while ! grep -q "networks done" $L/job51.log; do sleep 5; done
one() { set -- $1; m=$1; t=$2; shift 2; python -u clip6.py $m tag=$t model=0 parts=0-1 "$@" > $L/clip6_${t}_$m.log 2>&1; echo "$m $t $* | $(grep -o 'characters [0-9.]* bits' $L/clip6_${t}_$m.log | tr '\n' ' ') $(grep Error $L/clip6_${t}_$m.log | tail -n 1)"; }
export -f one
while read a; do for m in mice2 mice1; do echo "$m $a"; done; done <<R | xargs -P 2 -I{} bash -c 'one "{}"'
e1 shift=1
e2 soft=.5 beta=10
e3 soft=.5 beta=20
e4 soft=1 beta=20
e5 soft=.5 beta=20 shift=1 drop=.5
R
for m in mice2 mice1; do python -u belief13.py $m parts=2 reg=.1 ws=.45,.7,1 ev=c2,e1,e2,e3,e4,e5,e1+e5 rs=.8,1,1.3,1.7,2.2 > $L/belief13_e_$m.log 2>&1; grep -h " | rank\|Error" $L/belief13_e_$m.log | cut -c1-250; done
echo finished
