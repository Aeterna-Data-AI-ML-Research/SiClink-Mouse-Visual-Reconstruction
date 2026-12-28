# EXP262: predictions of all practice images for each of the eight parts by models that never saw the part, then the ideas about the belief on all characters
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 X L
python -c 'import scipy' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
one() { set -- $1; [ -f $X/e_mice2_6_$1$2.npz ] || python predict.py pool _$1$2 $3 $2 whole > $L/pred30_$1$2.log 2>&1; grep -h "share\|Error" $L/pred30_$1$2.log | tr '\n' ' '; echo; }
export -f one
(echo "R 0 u1"; echo "Q 0 v1"; for k in 1 2 3 4 5 6 7; do echo "R $k r$k"; echo "Q $k q$k"; done) | xargs -P 3 -I{} bash -c 'one "{}"'
python folds.py || exit 1
for m in mice1 mice2; do python belief8.py $m > $L/belief8_$m.log 2>&1 & done; wait
grep -hv "common slope" $L/belief8_mice?.log; cp $X/belief8_*.npz $L/
echo finished
