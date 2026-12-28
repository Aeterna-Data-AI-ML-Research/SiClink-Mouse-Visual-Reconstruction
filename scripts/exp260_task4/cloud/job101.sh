# EXP262: does the learned prior hurt shapes that are NOT ordinary characters? Simulated responses (20 repeats) to 80 images each of: other font characters (1), two halves (2, 5), three parts (6), own image left out; drawn with the weights of n3 (sb) and with the prior learned from all check characters (sq)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
P=${PRIOR:-p1}
one() { set -- $1; m=$1; o=$2; t=$3; shift 3; [ -f $L/v_${o}_$m.npz ] && return; python mbr.py $m _XBN poolxbn $(cat $L/w_n3.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 rep=20 sim=80 simk=1,2,5,6 only=20 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log | cut -c1-200; grep -h "simulated.*temperature" $L/draw16_${o}_$m.log | sed 's/.*| simulated/simulated/' | cut -c1-200; }
export -f one
while ps -eo args | grep -q "[j]ob99.sh"; do sleep 1; done
printf '%s\n' "mice1 s$P 3.5 imgw=${P}_all" "mice2 s$P 3.5 imgw=${P}_all" "mice1 sb 3.5" "mice2 sb 3.5" | xargs -P 1 -I{} bash -c 'one "{}"'
echo finished
