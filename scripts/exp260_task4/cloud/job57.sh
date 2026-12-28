# EXP262: practice set of today (old) against the one with all 24 further families (all): simulated responses to simple and composed signs, 20 and 5 repeats, and the real check characters (5). No test recordings here.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python ../exp262_new/widepool2.py pool _famb _fam,_fam2,_fam3 _V > $L/all_weights.txt 2> $L/all_names.txt || { cat $L/all_names.txt; exit 1; }; W=$(cat $L/all_weights.txt); O=$(python -c "print(','.join(['1','1','1','.5']+['0']*30))"); export W O
one() { set -- $1; m=$1; n=$2; K=$3; t=$4; r=$5; python mbr.py $m _V poolv $K best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t rep=$r sim=80 simk=1,2,3,12,13,30,31,32,33 out=_$n > $L/draw9_${n}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n.npz $L/v_${n}_$m.npz; echo "$n $m done"; grep -h Error $L/draw9_${n}_$m.log; }
export -f one
printf '%s\n' "mice1 old20 $O 3.5 20" "mice1 all20 $W 3.5 20" "mice2 old20 $O 2 20" "mice2 all20 $W 2 20" "mice1 old5 $O 2.5 5" "mice1 all5 $W 2.5 5" "mice2 old5 $O 1.5 5" "mice2 all5 $W 1.5 5" | xargs -P 3 -I{} bash -c 'one "{}"'
echo finished
