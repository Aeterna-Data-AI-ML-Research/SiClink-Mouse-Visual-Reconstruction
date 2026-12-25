# EXP260: drawings improved for the best expected score (mbr.py), after job8
cd /workspace/siclink/scripts/exp260_task4 || exit 1; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
while pgrep -f '[b]ash job8.sh' > /dev/null; do sleep 2; done
K=1,1,1,.5,0,0,0,0,0,0
for m in mice2 mice1; do python mbr.py $m _AO poolo $K y0 temp=1,3 steps=40 n=24; done
