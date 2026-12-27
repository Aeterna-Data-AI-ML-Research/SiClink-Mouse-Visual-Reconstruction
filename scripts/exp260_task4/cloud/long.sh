cd /workspace/siclink/scripts/exp260_task4
cat > long.sh <<'Y'
# EXP260: how long and from how many starts the drawings should be adjusted (343 check characters, 5 repeats, second-stage models v1-v4)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=/workspace/siclink/out; K=1,1,1,.5,0,0,0,0,0,0
r() { n=$1; shift; for try in 1 2 3 4; do python mbr.py "$@" > $L/long_$n.log 2>&1 && return; sleep 20; done; }
r a1 mice1 _V poolo $K w2 rep=5 temp=2,3 steps=250 n=16 lr=.4 oof=oofv out=L1 &
sleep 8; r a2 mice2 _V poolo $K w2 rep=5 temp=1.5,2 steps=250 n=16 lr=.4 oof=oofv out=L1 &
sleep 8; r b1 mice1 _V poolo $K w2+w0+best rep=5 temp=2.5 steps=120 n=16 lr=.4 oof=oofv out=L2 &
sleep 8; r b2 mice2 _V poolo $K w2+w0+best rep=5 temp=1.5 steps=120 n=16 lr=.4 oof=oofv out=L2 &
wait
r c1 mice1 _V poolo $K w2 rep=5 temp=2.5 steps=600 n=16 lr=.4 oof=oofv out=L3 &
sleep 8; r c2 mice2 _V poolo $K w2 rep=5 temp=1.5 steps=600 n=16 lr=.4 oof=oofv out=L3 &
wait
Y
setsid nohup bash long.sh > /dev/null 2>&1 < /dev/null &
sleep 45; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; grep -l Error /workspace/siclink/out/long_*.log
