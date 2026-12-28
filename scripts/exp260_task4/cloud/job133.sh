# EXP262, Dec 27, 13:18: two more fresh seeds for mouse 2. Seed 11 gave "dense weight 1" +.46 +- .39 over "final" on held-out kinds (rule 1 of job130.sh wants two standard errors), while the 343 measured check characters gave +.69 +- .21.
# Rule, fixed before this run: mouse 2 uses "dense weight 1" only if the pooled seeds 11, 12, 13 (720 shapes of held-out kinds) show it above "final" by more than two standard errors; otherwise "final" (drawing o) stays.
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3; cd /workspace/siclink/scripts/exp260_task4 || exit 1
for s in 12 13; do python -u $X/broadgpu_confirm.py mice2 each=24 steps=60 n=16 seed=$s nk=1 > $L/confirm_mice2_$s.log 2>&1 & done; wait
for s in 12 13; do grep "AGAINST" $L/confirm_mice2_$s.log | cut -c1-260; done; echo finished
