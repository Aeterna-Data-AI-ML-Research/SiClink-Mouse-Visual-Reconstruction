# EXP262: job58's run for mouse 1 with 20 repeats again (it had run out of graphics memory next to three others); only the sorts that matter most first
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=$(cat $L/big_weights.txt)
while [ $(ps -eo args | grep -c "[m]br.py mice. _B") -gt 1 ]; do sleep 3; done
python mbr.py mice1 _B poolb $W best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=3.5 rep=20 sim=80 simk=3,30,31,1,2,12,13 only=20 out=_big20 > $L/draw9_big20_mice1.log 2>&1; cp $X/d_mice1_6_bestx_big20.npz $L/v_big20_mice1.npz; grep -h Error $L/draw9_big20_mice1.log
echo finished
