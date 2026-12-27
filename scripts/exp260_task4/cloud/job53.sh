# EXP262: does it matter from how many repeats the matching network and the regression learn, when the asked shapes have 16? (recordings 1-4 joined)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in mice2 mice1; do for k in 1 2 4 8 16; do python -u clip6.py $m rec=7 k7=$k tag=k$k model=0 parts=0-0 > $L/clip6_k${k}_$m.log 2>&1; echo "$m learned from $k repeats: $(grep -o 'characters [0-9.]* bits' $L/clip6_k${k}_$m.log)"; done
python -u belief13.py $m parts=1 rec=7 rep=16 ev=k1s16,k2s16,k4s16,k8s16,k16s16 reg=0 ws=0,.45,.7,1 rs=.6,.8,1,1.3,1.7,2.2 > $L/belief13_k_$m.log 2>&1; grep -h " | rank\|Error" $L/belief13_k_$m.log | cut -c1-250
for r in 2 4 16; do python -u belief13.py $m parts=1 rec=7 rep=16 regrep=$r reg=0,.1,.2,.4 ws=0 rs=.6,.8,1,1.3,1.7,2.2 > $L/belief13_rr${r}_$m.log 2>&1; echo "$m regression learned from $r repeats"; grep -h "reg 0.[124] - \|Error" $L/belief13_rr${r}_$m.log | cut -c1-250; done; done
echo finished
