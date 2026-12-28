# EXP262: what do the 24 families cost on real characters? Check characters only, 5 repeats, mouse 2 (the rest of job57 was stopped after its main results)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for n in old all; do W=1,1,1,.5$(printf ',0%.0s' $(seq 30)); [ $n = all ] && W=$(cat $L/all_weights.txt); python mbr.py mice2 _V poolv $W best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=1.5 rep=5 out=_c$n > $L/draw12_${n}_mice2.log 2>&1; cp $X/d_mice2_6_bestx_c$n.npz $L/v_c${n}_mice2.npz; grep -h "temperature\|Error" $L/draw12_${n}_mice2.log | cut -c1-900 | sed 's/^.*| check/check/'; done
echo finished
