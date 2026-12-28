# EXP262, Dec 27: confirmation on fresh shapes (replaces job128.sh, which never ran): broadgpu_confirm.py with four arms, per mouse seed 11 (240 shapes of held-out kinds) and ALL 343 check characters with their real measured responses.
# Rules, fixed before the run (12:58), per mouse:
# 1. Of "final", "dense same total", "dense weight 1" the arm with the highest mean on the held-out kinds is chosen if it beats "final" by more than two standard errors and seeds 3 and 4 of job127 point the same way; otherwise "final" stays.
# 2. A dense arm is dropped if it is below "final" by more than one standard error on the 343 measured check characters (real pictures of the hosts, real responses).
# 3. The chosen arm replaces the drawings of December 26 only if it beats "submitted Dec 26" by more than two standard errors on the held-out kinds and is not below it by more than one standard error on the measured check characters.
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3; cd /workspace/siclink/scripts/exp260_task4 || exit 1
for m in mice1 mice2; do python -u $X/broadgpu_confirm.py $m each=24 steps=60 n=16 seed=11 nk=1 check=343 > $L/confirm_${m}_11.log 2>&1 & done; wait
for m in mice1 mice2; do echo "== $m"; grep "all held\|AGAINST\|check characters" $L/confirm_${m}_11.log | cut -c1-260; done; echo finished
