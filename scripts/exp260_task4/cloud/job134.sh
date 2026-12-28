# EXP262, Dec 27, 13:34: is still more weight on the added kinds better? broadgpu_confirm.py arms=w: dense pictures at weight 1 (chosen), 2, 4; all added kinds at 2 and 4. Per mouse: all 343 measured check characters and seed 21 of held-out kinds.
# Rule, fixed before the run: an arm replaces "dense weight 1" only if it beats it by more than two standard errors on the 343 measured check characters AND is above it on the held-out kinds; the held-out kinds alone do not count,
# because they are themselves added kinds (more weight on them helps there by construction).
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3; cd /workspace/siclink/scripts/exp260_task4 || exit 1
for m in mice1 mice2; do python -u $X/broadgpu_confirm.py $m each=24 steps=60 n=16 seed=21 nk=1 check=343 arms=w > $L/weights_${m}_21.log 2>&1 & done; wait
for m in mice1 mice2; do echo "== $m"; grep "AGAINST\|light font\|24 families\|rare Uni" $L/weights_${m}_21.log | cut -c1-300; done; echo finished
