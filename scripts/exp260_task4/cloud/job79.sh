# EXP262: the complete final set with images drawn like the hosts' pictures (poolxn and the 640,000 simple signs, normalised) against z3: 343 real characters, 5 repeats. bigpool.npz on this machine is bigpooln.npz of the Mac
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python -u predict.py bigpool _bign u1,u2,u3,u4 0 whole 2>&1 | tail -n 2
python ../exp262_new/widepool3.py $(cat $X/w_n.txt) _XN _bign _XBN base=poolxn name=poolxbn > $L/w_n3.txt || exit 1; cut -c1-250 $L/w_n3.txt
while ps -eo args | grep -q "[j]ob78.sh"; do sleep 3; done
one() { set -- $1; m=$1; o=$2; t=$3; shift 3; python mbr.py $m _XBN poolxbn $(cat $L/w_n3.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log; }
export -f one
printf '%s\n' "mice1 n3 2.5 rep=5" "mice2 n3 1.5 rep=5" | xargs -P 1 -I{} bash -c 'one "{}"'
echo finished
