# EXP262: the full alignment with an anchor (a share of the samples only shifted), Task 4 parts 1 and 2, then Task 3 of mouse 2
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
one() { set -- $1; m=$1; k=$2; n=$3; st=$4; shift 4; [ $m = mice1 ] && t=2.5 || t=1.5
  for try in 1 2 3 4 5 6 7 8; do python mbr.py $m _E$k pool 1,1,1,.5,0,0,0,0,0,0 $st oof=oofE bad=bad$k full=1 fresh=10 temp=$t out=_$n$k "$@" > $L/draw_${n}_${m}_$k.log 2>&1; grep -q OutOfMemory $L/draw_${n}_${m}_$k.log || break; sleep 20; done
  cp $X/d_${m}_6_${st}x_$n$k.npz $L/ 2> /dev/null; grep -h "temperature.*official\|Error" $L/draw_${n}_${m}_$k.log | sed "s/^.*| check characters/$n $m $k/" | cut -c1-230; }
export -f one
(python t3gpu.py mice2 anchor=1 > $L/t3anchor_mice2.log 2>&1; grep "likeliest\|whole\|Error" $L/t3anchor_mice2.log | cut -c1-330) &
for k in 1 2; do for m in mice1 mice2; do echo "$m $k a best steps=120 n=16 lr=.4 anchor=.3"; echo "$m $k b best steps=120 n=16 lr=.4 anchor=.6"; done; done | xargs -P 2 -I{} bash -c 'one "{}"'
wait; echo finished
