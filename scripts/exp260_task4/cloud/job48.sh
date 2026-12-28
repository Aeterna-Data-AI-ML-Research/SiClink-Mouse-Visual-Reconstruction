# EXP262: drawings with the regression evidence at higher temperatures (the evidence itself sharpens the belief), and longer runs; compare with f (same without evidence, temperature 2.5 / 1.5). usage: lines of /tmp/list48.txt: mouse part name start options
while pgrep -f "[b]ash job45.sh" > /dev/null; do sleep 3; done; cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
one() { set -- $1; m=$1; k=$2; n=$3; st=$4; shift 4
  for try in 1 2 3 4 5 6 7 8; do python mbr.py $m _E$k pool 1,1,1,.5,0,0,0,0,0,0 $st oof=oofE bad=bad$k full=1 fresh=10 lr=.4 out=_$n$k "$@" > $L/draw_${n}_${m}_$k.log 2>&1; grep -q OutOfMemory $L/draw_${n}_${m}_$k.log || break; sleep 20; done
  cp $X/d_${m}_6_${st}x_$n$k.npz $L/ 2> /dev/null; grep -h "temperature.*official\|Error" $L/draw_${n}_${m}_$k.log | sed "s/^.*| check characters/$n $m $k/" | cut -c1-230; }
export -f one
[ -f /tmp/list48.txt ] || cat > /tmp/list48.txt <<'R'
mice1 1 ra best steps=120 n=16 temp=3.5 reg=curved:.2
mice2 1 ra best steps=120 n=16 temp=2.1 reg=curved:.2
mice1 2 ra best steps=120 n=16 temp=3.5 reg=curved:.2
mice2 2 ra best steps=120 n=16 temp=2.1 reg=curved:.2
mice2 1 g best steps=300 n=24 temp=1.5
mice1 1 g best steps=300 n=24 temp=2.5
R
xargs -P ${1:-2} -I{} bash -c 'one "{}"' < /tmp/list48.txt
echo finished
