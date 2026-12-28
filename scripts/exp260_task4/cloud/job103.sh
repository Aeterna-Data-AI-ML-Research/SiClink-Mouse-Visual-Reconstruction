# EXP262: 72,000 real rare characters (plango.py) added to the complete final practice set as a kind of its own (45), each picture with the weight of another font character. Official OCF, 343 check characters, 5 repeats, against n3 / qb (the same without them).
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python -c 'import scipy, PIL' 2>/dev/null || python -m pip install -q --break-system-packages scipy pillow > /dev/null 2>&1
( until [ -f $X/poolxn.npz ]; do sleep 1; done; python -u predict.py poolxn _XN u1,u2,u3,u4 0 whole > $L/predA.log 2>&1 ) & ( until [ -f $X/bigpool.npz ]; do sleep 1; done; python -u predict.py bigpool _bign u1,u2,u3,u4 0 whole > $L/predB.log 2>&1 ) &
( python -u predict.py poolrr _rr u1,u2,u3,u4 0 whole > $L/predC.log 2>&1 ) & wait
python ../exp262_new/widepool3.py $(cat $X/w_n.txt) _XN _bign _XBN base=poolxn name=poolxbn > $L/w_n3.txt || exit 1
python ../exp262_new/addpool.py poolxbn _XBN poolrr _rr poolxr _XR || exit 1
rm -f $X/poolxn.npz $X/bigpool.npz $X/e_mice?_6_XN.npz $X/e_mice?_6_bign.npz
echo "predictions ready $(date +%H:%M)"
one() { set -- $1; m=$1; o=$2; t=$3; w=$4; shift 4; python mbr.py $m _XR poolxr $(cat $L/w_n3.txt),$w best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 rep=5 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done $(date +%H:%M)"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log | cut -c1-200; }
export -f one
printf '%s\n' "mice1 r1 2.5 1" "mice2 r1 1.5 1" | xargs -P 1 -I{} bash -c 'one "{}"'
echo finished
