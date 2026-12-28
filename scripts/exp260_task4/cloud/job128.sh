# EXP262, Dec 27: confirmation of the final practice set on fresh shapes (broadgpu_confirm.py, rule in its header), seeds 11 to 13 per mouse. Waits for the dense set (job127). Training recordings and open pictures only.
X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3
while pgrep -f "[b]ash job127.sh" > /dev/null; do sleep 5; done; cd /workspace/siclink/scripts/exp260_task4 || exit 1
for s in 11 12 13; do for m in mice1 mice2; do python -u $X/broadgpu_confirm.py $m each=24 steps=60 n=16 seed=$s nk=1 > $L/confirm_${m}_$s.log 2>&1 & done; done; wait
for m in mice1 mice2; do for s in 11 12 13; do echo "$m seed $s: $(grep 'all held' $L/confirm_${m}_$s.log | cut -c1-200)"; done; done; echo finished
