# EXP262: the final drawing of the 600 real shapes (final_s.sh, setting k) on a rented machine. Input: belief samples and starting drawings made on the Mac before; the Task 4 test recordings themselves are not here (te = zeros).
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
python -c "import scipy, PIL" 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
for m in mice1 mice2; do
  python -u mbr.py $m _AB pool 1,1,1,.5,0,0,0,0,0,0 f2+best temp=3.5 steps=300 n=16 lr=.4 full=1 fresh=10 rep=20 oof=oofg states=n1 test=1 out=_k > $L/final_k_$m.log 2>&1 && cp $X/final_${m}_k.npz $L/ && echo "$m drawn"
  tail -n 1 $L/final_k_$m.log | cut -c1-300
done
echo finished
