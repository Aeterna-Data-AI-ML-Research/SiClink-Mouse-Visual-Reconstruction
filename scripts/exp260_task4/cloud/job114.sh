# EXP262: whole families held out: usual practice set against the usual one + all other invented families (broadgpu.py). Training recordings and open pictures only.
python -c 'import scipy, PIL' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
cd /tmp/siclink260 || exit 1; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
for m in mice1 mice2; do python -u broadgpu.py $m each=${1:-24} steps=60 n=16 seed=0 > $L/broad_$m.log 2>&1 & done; wait
tail -n 16 $L/broad_mice1.log | cut -c1-330; tail -n 16 $L/broad_mice2.log | cut -c1-330
echo finished
