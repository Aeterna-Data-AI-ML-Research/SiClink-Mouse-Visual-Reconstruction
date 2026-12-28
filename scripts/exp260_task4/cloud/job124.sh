# EXP262: learning curve of the practice set: a quarter, half or all of the added pictures (broad set and new kinds), same total weight, held-out families. Do twice as many pictures of the same kinds help? Training recordings only.
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8; cd /workspace/siclink/scripts/exp260_task4 || exit 1
for m in mice1 mice2; do for s in 3 4; do python -u $X/broadgpu_half.py $m each=24 steps=60 n=16 seed=$s nk=1 > $L/half_${m}_$s.log 2>&1 & done; done; wait
for m in mice1 mice2; do for s in 3 4; do echo "$m seed $s: $(grep 'all held' $L/half_${m}_$s.log | cut -c1-160)"; done; done; echo finished
