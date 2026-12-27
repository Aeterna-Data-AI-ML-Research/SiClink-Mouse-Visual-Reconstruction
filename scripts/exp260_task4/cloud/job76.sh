# EXP262: recombined and composed practice images drawn like the hosts' pictures (normalise.py) against the same images as they are: 343 real characters, 5 repeats, poolxv without the 640,000 simple signs, weights z3
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python -c 'import scipy' 2>/dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
[ -f $X/poolxn.npz ] || python ../exp262_new/normalise.py images poolxv poolxn np1 || exit 1
( python -u predict.py poolxv _XV u1,u2,u3,u4 0 whole 2>&1 | tail -n 2 ) & ( python -u predict.py np1 _N1 u1,u2,u3,u4 0 whole 2>&1 | tail -n 2 ) & wait
python ../exp262_new/normalise.py merge poolxv _XV np1 _N1 _XN || exit 1
one() { set -- $1; m=$1; e=$2; p=$3; o=$4; t=$5; shift 5; python mbr.py $m $e $p $(cat $X/w_n.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log; }
export -f one
printf '%s\n' "mice1 _XV poolxv n0 2.5 rep=5" "mice1 _XN poolxn n1 2.5 rep=5" "mice2 _XV poolxv n0 1.5 rep=5" "mice2 _XN poolxn n1 1.5 rep=5" | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
