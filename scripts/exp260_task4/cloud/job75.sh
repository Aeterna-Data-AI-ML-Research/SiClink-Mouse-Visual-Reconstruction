# EXP262: 300,000 more characters of two halves and 100,000 of three parts, same total weight per sort (z4) against z3 / z1: real characters (5 repeats) and the simulated shapes of job73 (20 repeats)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python ../exp262_new/halfpool.py 300000 100000 || exit 1
python -u predict.py halfpool _half u1,u2,u3,u4 0 whole 2>&1 | tail -n 3
while ps -eo args | grep -q "[j]ob73.sh"; do sleep 3; done
python ../exp262_new/addhalf.py $(cat $L/w_z1.txt) _XB _half _XC > $L/w_z4.txt || exit 1; cut -c1-160 $L/w_z4.txt
one() { set -- $1; m=$1; n=$2; o=$3; t=$4; shift 4; python mbr.py $m _XC poolxc $(cat $L/w_$n.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 out=_$o "$@" > $L/draw15_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done"; } || echo "$o $m FAILED"; grep -h Error $L/draw15_${o}_$m.log; }
export -f one
Q="rep=20 sim=80 simk=1,2,5,6 only=20"
printf '%s\n' "mice1 z4 z4 2.5 rep=5" "mice2 z4 z4 1.5 rep=5" "mice1 z4 s4 3.5 $Q" "mice2 z4 s4 2 $Q" | xargs -P 1 -I{} bash -c 'one "{}"'
python -u predict.py halfpool _halfG g1,g2,g3,g4 -1 whole 2>&1 | tail -n 3
echo finished
