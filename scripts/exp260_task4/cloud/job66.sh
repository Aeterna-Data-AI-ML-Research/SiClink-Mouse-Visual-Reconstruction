# EXP262: predictions of the final models g1-g4 (all characters) for the 640,000 simple signs, for the drawings on the Mac. Starts when job65 has its own predictions.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
while [ ! -f $X/e_mice2_6_big.npz ]; do sleep 5; done; sleep 20
python -u predict.py bigpool _bigG g1,g2,g3,g4 -1 whole 2>&1 | tail -n 3
ls -la $X/*bigG*
echo finished
