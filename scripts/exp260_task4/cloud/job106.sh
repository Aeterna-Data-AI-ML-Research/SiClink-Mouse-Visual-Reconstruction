# EXP262: GlyphWiki glyphs (kind 46) with a third and a tenth of the weight of another font character; after job105.sh.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
until grep -q '^finished' $L/job105.log; do sleep 3; done
one() { set -- $1; m=$1; o=$2; t=$3; w=$4; shift 4; python mbr.py $m _XG poolxg $(cat $L/w_n3.txt),$w best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t prior=1 rep=5 out=_$o "$@" > $L/draw16_${o}_$m.log 2>&1 && { cp $X/d_${m}_6_bestx_$o.npz $L/v_${o}_$m.npz; echo "$o $m done $(date +%H:%M)"; } || echo "$o $m FAILED"; grep -h Error $L/draw16_${o}_$m.log | cut -c1-200; }
export -f one
printf '%s\n' "mice1 g03 2.5 1,.3" "mice2 g03 1.5 1,.3" "mice1 g01 2.5 1,.1" "mice2 g01 1.5 1,.1" | xargs -P 1 -I{} bash -c 'one "{}"'
echo finished
