# EXP260: fair test of the second stage (disc.py), 343 check characters, 5 real repeats, start = drawing network w0 (trained with u1-u4): beliefs from u1-u4 with errors of r1-r7 against v1-v4 with errors of q1-q7
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/siclink/scripts/exp260_task4; X=/tmp/siclink260; L=/workspace/siclink/out
run() { o=$1; shift; for try in 1 2 3 4 5 6; do while [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 6500 ]; do sleep 2; done; "$@" > $o 2>&1 && return; sleep 5; done; }
for i in 6 7; do while [ ! -f $L/core_q$i.pt ]; do sleep 2; done; run $L/pred_q$i.log python predict.py pool _q$i q$i $i; done
python oof.py prefix=q out=oofv
K=1,1,1,.5,0,0,0,0,0,0
for s in "mice2 U oofu" "mice2 V oofv" "mice1 U oofu" "mice1 V oofv"; do set -- $s
  run $L/fair_$1_$2.log python mbr.py $1 _$2 poolo $K w0 rep=5 temp=1,1.5,2,3 steps=60 n=16 lr=.4 oof=$3 out=t$2 &
  sleep 15
done; wait
echo finished
