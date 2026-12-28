# EXP262: how freely may the search move? cost per change and temperature of the moves; simulated font / strokes / kana / beside each other (40 each) and every 8th check character. Mouse 1, 20 repeats.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L; W=$(cat $L/all_weights.txt); export W
while ps -eo args | grep -q "[j]ob60.sh"; do sleep 3; done
one() { set -- $1; m=$1; n=$2; shift 2; python mbr.py $m _V poolv $W best oof=oofu full=1 fresh=10 lr=.4 steps=60 n=16 temp=3.5 rep=20 sim=40 simk=1,3,12,30 only=8 out=_$n "$@" > $L/draw11_${n}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n.npz $L/v_${n}_$m.npz; echo "$n $m done"; grep -h Error $L/draw11_${n}_$m.log; }
export -f one
xargs -P 3 -I{} bash -c 'one "{}"' <<'R'
mice1 w0
mice1 w1 chain=u:12:48:2:1
mice1 w2 chain=u:12:48:6:3.5
mice1 w3 chain=u:12:48:0:.5
mice1 w4 chain=u:30:48:3:1
R
echo finished
