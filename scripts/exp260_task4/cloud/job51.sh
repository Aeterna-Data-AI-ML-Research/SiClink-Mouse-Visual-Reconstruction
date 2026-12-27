# EXP262: fold predictions and matching networks again (new machine), then variants of the drawing step with both extra evidences on part 1 (compare with nc: 120 steps, n=16, start best, temperatures 7 / 4.2)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python -c 'import scipy' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
pre() { set -- $1; [ -f $X/e_mice2_6_$1$2.npz ] || python predict.py pool _$1$2 $3 $2 whole > $L/pred30_$1$2.log 2>&1; grep -h "Error" $L/pred30_$1$2.log; }
export -f pre
(echo "R 0 u1"; echo "Q 0 v1"; for k in 1 2 3 4 5 6 7; do echo "R $k r$k"; echo "Q $k q$k"; done) | xargs -P 3 -I{} bash -c 'pre "{}"'
[ -f $X/e_mice2_6_E7.npz ] || python folds.py > $L/folds.log 2>&1 || exit 1
echo "predictions done $(date)"
for m in mice2 mice1; do python -u clip6.py $m tag=c2 model=0 parts=0-7 > $L/clip6_c2_$m.log 2>&1 & done; wait
grep -h "c2 x 0.7\|Error" $L/clip6_c2_mice?.log | cut -c1-200; echo "networks done $(date)"
one() { set -- $1; m=$1; k=$2; n=$3; st=$4; shift 4
  for try in 1 2 3 4 5 6 7 8; do python mbr.py $m _E$k pool 1,1,1,.5,0,0,0,0,0,0 $st oof=oofE bad=bad$k full=1 fresh=10 out=_$n$k "$@" > $L/draw_${n}_${m}_$k.log 2>&1; grep -q OutOfMemory $L/draw_${n}_${m}_$k.log || break; sleep 20; done
  cp $X/d_${m}_6_${st}x_$n$k.npz $L/ 2> /dev/null; grep -h "temperature.*official\|Error" $L/draw_${n}_${m}_$k.log | sed "s/^.*| check characters/$n $m $k/" | cut -c1-230; }
export -f one
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
xargs -P 2 -I{} bash -c 'one "{}"' < cloud51.txt
echo finished
