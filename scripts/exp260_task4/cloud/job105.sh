# EXP262: real glyphs of GlyphWiki (gwiki.py) as kind 46 on top of job103.sh. Open data, training recordings only.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
[ -s $X/gw.npz ] || OMP_NUM_THREADS=1 python -u ../exp262_new/gwiki.py make $X/dump_newest_only.txt 6 $X/gw.npz 13.2 .2 .94 || exit 1
export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
until grep -q '^finished' $L/job104.log; do sleep 3; done
python -u ../exp262_new/gwdedupe.py $X/gw.npz .93 poolgw || exit 1
python -u predict.py poolgw _gw u1,u2,u3,u4 0 whole 2>&1 | tail -n 2
python ../exp262_new/addpool.py poolxr _XR poolgw _gw poolxg _XG 46 || exit 1
echo "predictions ready $(date +%H:%M)"
one() { set -- $1; m=$1; o=$2; t=$3; w=$4; shift 4; python mbr.py $m _XG poolxg $(cat $L/w_n3.txt),$w best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 rep=5 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done $(date +%H:%M)"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log | cut -c1-200; }
export -f one
printf '%s\n' "mice1 g1 2.5 1,1" "mice2 g1 1.5 1,1" | xargs -P 1 -I{} bash -c 'one "{}"'
echo finished
