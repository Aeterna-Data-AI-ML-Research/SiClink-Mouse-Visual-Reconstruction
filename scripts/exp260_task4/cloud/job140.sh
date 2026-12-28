# EXP265: one more arm for job139.sh's test: the first 250 pictures per program at the SHARE that "dense, weight 1" gave the programs, without the further pictures. Same shapes and responses (seed 2). Report only: separates pictures from share.
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6; cd /workspace/siclink/scripts/exp260_task4 || exit 1
for m in mice1 mice2; do python -u $X/broadgpu_dn.py $m each=24 steps=60 n=16 seed=2 check=343 arms=share > $L/share_$m.log 2>&1 & done; wait
for m in mice1 mice2; do echo "== $m"; grep "official" $L/share_$m.log | cut -c1-200; tail -n 14 $L/share_$m.log | cut -c1-200; done; echo finished
