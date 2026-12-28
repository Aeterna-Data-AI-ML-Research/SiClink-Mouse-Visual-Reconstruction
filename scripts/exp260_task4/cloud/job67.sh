# EXP262: belief at two temperatures at once (mixt=) against one, extra evidence, parts 1 and 2, 120 steps; reference nc (temperatures 7 / 4.2, one temperature)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
while ps -eo args | grep -q "[j]ob61.sh"; do sleep 3; done
one() { set -- $1; m=$1; k=$2; n=$3; shift 3; python mbr.py $m _E$k pool 1,1,1,.5,0,0,0,0,0,0 best oof=oofE bad=bad$k full=1 fresh=10 steps=120 n=16 lr=.4 out=_$n$k reg=curved:.1 net=c2:.7 "$@" > $L/draw6_$n${k}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n$k.npz $L/p_$n${k}_$m.npz; echo "$n $k $m done"; grep -h "Error" $L/draw6_$n${k}_$m.log; }
export -f one
for k in 1 2; do echo "mice1 $k ia temp=7 mixt=.5,1.6"; echo "mice2 $k ia temp=4.2 mixt=.5,1.6"; done | xargs -P 3 -I{} bash -c 'one "{}"'
echo finished
