# EXP262: variants of the drawing step with the full alignment, part 1 and 2 of the characters (344 each), after part 4 of job31.sh: longer, more samples per step, second start (blurred mean of the belief)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
one() { set -- $1; m=$1; k=$2; n=$3; st=$4; shift 4; [ $m = mice1 ] && t=2.5 || t=1.5
  for try in 1 2 3 4 5; do python mbr.py $m _E$k pool 1,1,1,.5,0,0,0,0,0,0 $st oof=oofE bad=bad$k full=1 fresh=10 temp=$t out=_$n$k "$@" > $L/draw_${n}_${m}_$k.log 2>&1; grep -q OutOfMemory $L/draw_${n}_${m}_$k.log || break; sleep 20; done
  cp $X/d_${m}_6_${st}x_$n$k.npz $L/ 2> /dev/null; grep -h "temperature.*official\|Error" $L/draw_${n}_${m}_$k.log | sed "s/^.*| check characters/$n $m $k/" | cut -c1-230; }
export -f one
while [ $(ls $X/d_mice2_6_bestx_f4.npz 2> /dev/null | wc -l) -lt 1 ]; do sleep 3; done
pkill -f '[x]args -P 3'                                               # four parts are enough for the comparison with the submitted settings
sleep 1; pkill -f '[m]br.py mice. _E[567]'
for k in 1 2; do for m in mice1 mice2; do echo "$m $k g best steps=300 n=24 lr=.4"; echo "$m $k h best steps=120 n=64 lr=.4"; echo "$m $k i mean steps=120 n=24 lr=.4"; done; done | xargs -P 3 -I{} bash -c 'one "{}"'
echo finished
