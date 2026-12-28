# EXP262: settings of the matching network (clip6.py), parts 0 and 1, both mice; score = information about left-out training characters (bits), then the stand-in of belief12.py
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True L
one() { set -- $1; m=$1; t=$2; shift 2; python -u clip6.py $m tag=$t parts=0-1 "$@" > $L/clip6_${t}_$m.log 2>&1; echo "$m $t $* | $(grep -o 'characters [0-9.]* bits' $L/clip6_${t}_$m.log | tr '\n' ' ') $(grep Error $L/clip6_${t}_$m.log | tail -n 1) $(grep " $t x 0.7 \| $t x 0.45 " $L/clip6_${t}_$m.log | grep -v wrong | cut -c50-130 | tr '\n' ' ')"; }
export -f one
while read a; do for m in mice2 mice1; do echo "$m $a"; done; done <<R | xargs -P 4 -I{} bash -c 'one "{}"'
c0 steps=1200
c1 drop=.6 wd=.1
c2 model=0
c3 steps=500
c4 mix=0
c5 hid=2048 dim=512 drop=.6
c6 lr=.0004
c7 mix=1 drop=.5
R
echo finished
