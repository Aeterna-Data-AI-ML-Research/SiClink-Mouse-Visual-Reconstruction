# EXP262: practice set of today (old) against the one with kana, radicals, Yi and other families (wide), simulated responses to all of these families, and the real check characters. No test recordings here.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python ../exp262_new/widepool.py pool _famb _fam _W share=.03 > $L/wide_weights.txt 2> $L/wide_names.txt; cat $L/wide_names.txt; W=$(cat $L/wide_weights.txt); O=$(python -c "print(','.join(['1','1','1','.5']+['0']*22))"); export W O
one() { set -- $1; m=$1; n=$2; K=$3; t=$4; r=$5; python mbr.py $m _W poolw $K best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t rep=$r sim=80 simk=1,2,3,10,12,13,15,16 out=_$n > $L/draw8_${n}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n.npz $L/w_${n}_$m.npz; grep -h "temperature.*official\|Error" $L/draw8_${n}_$m.log | sed "s/^.*| /$n $m /" | cut -c1-200; }
export -f one
printf '%s\n' "mice1 old5 $O 2.5 5" "mice1 wide5 $W 2.5 5" "mice2 old5 $O 1.5 5" "mice2 wide5 $W 1.5 5" | xargs -P 2 -I{} bash -c 'one "{}"'
printf '%s\n' "mice1 old20 $O 3.5 20" "mice1 wide20 $W 3.5 20" "mice2 old20 $O 2 20" "mice2 wide20 $W 2 20" | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
