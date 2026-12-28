# EXP262: predictions of the final models g1-g4 for the images drawn like the hosts' pictures (normalise.py), for the drawings on the Mac
cd /workspace/siclink/scripts/exp260_task4 || exit 1; export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
( python -u predict.py np1 _N1G g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2 ) & ( python -u predict.py np2 _N2G g1,g2,g3,g4 -1 whole 2>&1 | tail -n 2 ) & wait
echo finished
