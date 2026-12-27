# EXP262: search around the best practice images (chain.py) against the practice set alone, the same simulated shapes and noise as job57 'all20'
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
[ -f $X/resp_u.pt ] || python respond.py u u1,u2,u3,u4 || exit 1
W=$(cat $L/all_weights.txt)
for m in mice1 mice2; do
t=3.5; [ $m = mice2 ] && t=2
python mbr.py $m _V poolv $W best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t rep=20 sim=80 simk=1,3,12,30 only=8 chain=u:24:64:1 out=_ch20 > $L/draw10_ch20_$m.log 2>&1; cp $X/d_${m}_6_bestx_ch20.npz $L/v_ch20_$m.npz; grep -h "temperature\|Error\|checked" $L/draw10_ch20_$m.log | cut -c1-240
done
echo finished
