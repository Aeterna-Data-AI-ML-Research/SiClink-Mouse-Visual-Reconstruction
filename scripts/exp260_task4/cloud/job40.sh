# EXP262: drawings with the corrected (fair) extra evidence of a regression from responses to images, parts 1 and 2, full alignment; compare with f1, f2 (same settings without it)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
one() { set -- $1; m=$1; k=$2; n=$3; st=$4; shift 4
  for try in 1 2 3 4 5 6 7 8; do python mbr.py $m _E$k pool 1,1,1,.5,0,0,0,0,0,0 $st oof=oofE bad=bad$k steps=120 n=16 lr=.4 out=_$n$k "$@" > $L/draw_${n}_${m}_$k.log 2>&1; grep -q OutOfMemory $L/draw_${n}_${m}_$k.log || break; sleep 20; done
  cp $X/d_${m}_6_${st}x_$n$k.npz $L/ 2> /dev/null; grep -h "temperature.*official\|Error" $L/draw_${n}_${m}_$k.log | sed "s/^.*| check characters/$n $m $k/" | cut -c1-230; }
export -f one
for k in 1 2; do for x in "mice2 1.5" "mice1 2.5"; do set -- $x; echo "$1 $k r best full=1 fresh=10 temp=$2 reg=curved:.2"; echo "$1 $k t best full=1 fresh=10 temp=$2 reg=curved:.4"; done; done | xargs -P 3 -I{} bash -c 'one "{}"'
echo finished
