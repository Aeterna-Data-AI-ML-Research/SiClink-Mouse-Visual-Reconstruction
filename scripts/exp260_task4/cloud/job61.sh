# EXP262: confirmation of the chosen setting (extra evidence, 300 steps, temperatures 7 / 4.2) against f on parts that were not used for any choice: 5, 6, 7, 0. Nothing is chosen here. Mouse 1 also with the low evidence weights planned for the real shapes.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
while ps -eo args | grep -q "[j]ob5[68].sh"; do sleep 5; done
one() { set -- $1; m=$1; k=$2; n=$3; shift 3; python mbr.py $m _E$k pool 1,1,1,.5,0,0,0,0,0,0 best oof=oofE bad=bad$k full=1 fresh=10 steps=300 n=16 lr=.4 out=_$n$k "$@" > $L/draw6_$n${k}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n$k.npz $L/p_$n${k}_$m.npz; echo "$n $k $m done"; grep -h "Error" $L/draw6_$n${k}_$m.log; }
export -f one
for k in 5 6; do echo "mice1 $k ha reg=curved:.1 net=c2:.7 temp=7"; echo "mice2 $k ha reg=curved:.1 net=c2:.7 temp=4.2"; echo "mice1 $k hl reg=curved:.05 net=c2:.3 temp=5"; done > /tmp/list61
for k in 7 0; do echo "mice1 $k ha reg=curved:.1 net=c2:.7 temp=7"; echo "mice2 $k ha reg=curved:.1 net=c2:.7 temp=4.2"; done >> /tmp/list61
xargs -P 3 -I{} bash -c 'one "{}"' < /tmp/list61
echo finished
