# EXP262, Dec 27, 14:01: job134 gave mouse 2 "all added kinds x4" +2.27 +- .34 over "dense weight 1" on the 343 measured check characters and +1.32 +- .40 on held-out kinds (rule met; mouse 1: rule not met, held-out kinds below).
# Where does it end for mouse 2? arms=x: x4 (reference), x8, x16, old set switched off; all 343 measured check characters and fresh seed 22.
# Rule, fixed before the run: an arm replaces x4 only if it beats it by more than two standard errors on the measured check characters AND is above it on the held-out kinds.
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=6 OMP_NUM_THREADS=6; cd /workspace/siclink/scripts/exp260_task4 || exit 1
python -u $X/broadgpu_confirm.py mice2 each=24 steps=60 n=16 seed=22 nk=1 check=343 arms=x > $L/weightsx_mice2_22.log 2>&1
grep "AGAINST\|light font\|24 families\|rare Uni" $L/weightsx_mice2_22.log | cut -c1-300; echo finished
