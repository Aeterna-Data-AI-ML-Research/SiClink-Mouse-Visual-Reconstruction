# EXP262: the full setting of the belief with the old and the corrected model error (fullgpu.py), 343 check characters per mouse at the noise of 20 trials. Training recordings and open pictures only.
python -c 'import scipy, PIL' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
cd /tmp/siclink260 || exit 1; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
for m in mice1 mice2; do python -u fullgpu.py $m $@ > $L/full_$m.log 2>&1 & done; wait
grep -h "official\|bits" $L/full_mice?.log | cut -c1-230
echo finished
