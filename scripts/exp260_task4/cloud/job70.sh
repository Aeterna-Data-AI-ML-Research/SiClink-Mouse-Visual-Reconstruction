# EXP262: temperature again, now that the weights of the practice images are not tempered any more: full setting of job69 (xw, temperature 3.5) with 2.5 and 4.9, 1,031 characters per mouse, 16 repeats
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
while ps -eo args | grep -q "[j]ob69.sh"; do sleep 3; done
export A=$(cat $L/all_weights.txt)
one() { set -- $1; m=$1; k=$2; n=$3; shift 3; python mbr.py $m _Z${k}V poolv $A best rec=7 rep=16 oof=oofz bad=bad$k full=1 fresh=10 lr=.4 steps=120 n=16 prior=1 out=_$n$k "$@" > $L/draw7_$n${k}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n$k.npz $L/r7_$n${k}_$m.npz; echo "$n $k $m done"; grep -h "Error" $L/draw7_$n${k}_$m.log; }
export -f one
for k in 1 2 3; do for t in "yl 2.5" "yh 4.9"; do set -- $t; echo "mice1 $k $1 reg=curved:.05 regrep=4 net=c2s16:.3 temp=$2"; echo "mice2 $k $1 reg=curved:.1 regrep=4 net=c2s16:.7 temp=$2"; done; done | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
