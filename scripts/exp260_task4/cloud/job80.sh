# EXP262: which practice shapes help on real characters? n5: 480,000 more composed signs, same total weight; c4 / cq: composed signs with 4 times / a quarter of their weight. 343 real characters, 5 repeats, against n3 (job79)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
( export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; python ../exp262_new/moresigns.py make 480000 ) || exit 1
python ../exp262_new/normalise.py images moreraw moren npm || exit 1; rm -f $X/npm.npz $X/moreraw.npz
while [ ! -s $L/w_n3.txt ]; do sleep 3; done
python -u predict.py moren _more u1,u2,u3,u4 0 whole 2>&1 | tail -n 2
python ../exp262_new/moresigns.py join poolxbn _XBN moren _more poolxc _XC $(cat $L/w_n3.txt) > $L/w_n5.txt || exit 1
python - <<'P'
import os
L = os.environ['L']
w = [float(x) for x in open(L + '/w_n3.txt').read().split(',')]
for n, f in (('c4', 4), ('cq', .25)):
    open(f'{L}/w_{n}.txt', 'w').write(','.join(f'{x * f if 41 <= i <= 44 else x:.5f}' for i, x in enumerate(w)))
P
while ps -eo args | grep -q "[j]ob79.sh"; do sleep 3; done
one() { set -- $1; m=$1; o=$2; e=$3; p=$4; t=$5; shift 5; python mbr.py $m $e $p $(cat $L/w_$o.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log; }
export -f one
printf '%s\n' "mice1 n5 _XC poolxc 2.5 rep=5" "mice2 n5 _XC poolxc 1.5 rep=5" "mice1 c4 _XBN poolxbn 2.5 rep=5" "mice2 c4 _XBN poolxbn 1.5 rep=5" "mice1 cq _XBN poolxbn 2.5 rep=5" "mice2 cq _XBN poolxbn 1.5 rep=5" | xargs -P 1 -I{} bash -c 'one "{}"'
echo finished
