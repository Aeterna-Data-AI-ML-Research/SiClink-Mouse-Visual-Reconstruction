# EXP262: drawings for all parts: submitted settings (shifts only) against the official alignment inside the drawing step. usage: job31.sh name parts "options"   -> out/draw_{name}.log, saved scores /tmp/siclink260/d_*_best x _{name}{part}
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
one() { set -- $1; m=$1; k=$2; n=$3; shift 3; [ $m = mice1 ] && t=2.5 || t=1.5
  for try in 1 2 3 4 5; do python mbr.py $m _E$k pool 1,1,1,.5,0,0,0,0,0,0 best oof=oofE bad=bad$k steps=120 n=16 lr=.4 temp=$t out=_$n$k "$@" > $L/draw_${n}_${m}_$k.log 2>&1; grep -q OutOfMemory $L/draw_${n}_${m}_$k.log || break; sleep 20; done
  cp $X/d_${m}_6_bestx_$n$k.npz $L/ 2> /dev/null; grep -h "temperature.*official\|Error" $L/draw_${n}_${m}_$k.log | sed "s/^.*| check characters/$n $m $k/" | cut -c1-230; }
export -f one
while pgrep -f '[b]ash job30.sh' > /dev/null; do sleep 2; done
for k in 1 2 3 4 5 6 7; do for m in mice1 mice2; do echo "$m $k s full=0"; echo "$m $k f full=1 fresh=10"; done; done | xargs -P 3 -I{} bash -c 'one "{}"'
echo finished
