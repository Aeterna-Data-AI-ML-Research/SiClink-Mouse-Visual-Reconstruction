# EXP262: corrected model error and sharper belief against the ones in use, drawings of check characters at the noise of 20 trials (errgpu.py). Training recordings and open pictures only.
python -c 'import scipy, PIL' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
cd /tmp/siclink260 || exit 1; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
for m in mice1 mice2; do python -u errgpu.py $m > $L/err_$m.log 2>&1 & done; wait
tail -n 7 $L/err_mice1.log | cut -c1-230; tail -n 7 $L/err_mice2.log | cut -c1-230
