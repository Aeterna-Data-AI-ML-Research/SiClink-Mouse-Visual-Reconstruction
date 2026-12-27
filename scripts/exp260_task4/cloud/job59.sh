# EXP262: extra evidence with 16 repeats on the characters of parts 1 to 3 (1,031 per mouse, recordings 1-4 joined, everything learned from 4 repeats). Starts when job57 is done.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
for m in mice1 mice2; do python rep16b.py $m 1,2,3 > $L/rep16b_$m.log 2>&1 & done; wait; tail -qn 1 $L/rep16b_mice?.log
for m in mice1 mice2; do python -u clip6.py $m rec=7 tag=c2 model=0 parts=1-3 > $L/clip6_r7p_$m.log 2>&1; grep -h "bits\|Error" $L/clip6_r7p_$m.log | cut -c1-160 | tail -n 3; done
while ps -eo args | grep -q "[j]ob57.sh"; do sleep 5; done
one() { set -- $1; m=$1; k=$2; n=$3; shift 3; python mbr.py $m _Z$k pool 1,1,1,.5,0,0,0,0,0,0 best rec=7 rep=16 oof=oofz bad=bad$k full=1 fresh=10 lr=.4 steps=120 n=16 out=_$n$k "$@" > $L/draw7_$n${k}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n$k.npz $L/r7_$n${k}_$m.npz; echo "$n $k $m done"; grep -h "Error" $L/draw7_$n${k}_$m.log; }
export -f one
for k in 1 2 3; do echo "mice1 $k xn temp=3"; echo "mice1 $k xl reg=curved:.05 regrep=4 net=c2s16:.3 temp=3.5"; echo "mice1 $k xm reg=curved:.1 regrep=4 net=c2s16:.45 temp=4.5"; echo "mice1 $k xf reg=curved:.1 regrep=4 net=c2s16:.7 temp=6"; echo "mice2 $k xn temp=2.5"; echo "mice2 $k xf reg=curved:.1 regrep=4 net=c2s16:.7 temp=3.5"; done | xargs -P 3 -I{} bash -c 'one "{}"'
echo finished
