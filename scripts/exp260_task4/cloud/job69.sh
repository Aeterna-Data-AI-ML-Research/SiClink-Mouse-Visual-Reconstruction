# EXP262: rehearsal of the final setting as a whole on 1,031 real characters per mouse with 16 repeats: wide practice set with corrected weights AND extra evidence, against the old set with the same evidence (xl / xf of job59)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python -u rep16v.py 1,2,3 2>&1 | tail -n 4
while ps -eo args | grep -q "[j]ob59.sh"; do sleep 3; done
export A=$(cat $L/all_weights.txt)
for m in mice1 mice2; do python -u clip6.py $m rec=7 tag=c2 model=0 parts=1-3 pool=poolv kinds=$A suf=V > $L/clip6_r7v_$m.log 2>&1 & done; wait; grep -h "bits\|Error" $L/clip6_r7v_mice?.log | cut -c1-160
one() { set -- $1; m=$1; k=$2; n=$3; shift 3; python mbr.py $m _Z${k}V poolv $A best rec=7 rep=16 oof=oofz bad=bad$k full=1 fresh=10 lr=.4 steps=120 n=16 prior=1 out=_$n$k "$@" > $L/draw7_$n${k}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n$k.npz $L/r7_$n${k}_$m.npz; echo "$n $k $m done"; grep -h "Error" $L/draw7_$n${k}_$m.log; }
export -f one
for k in 1 2 3; do echo "mice1 $k xw reg=curved:.05 regrep=4 net=c2s16:.3 temp=3.5"; echo "mice2 $k xw reg=curved:.1 regrep=4 net=c2s16:.7 temp=3.5"; done | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
