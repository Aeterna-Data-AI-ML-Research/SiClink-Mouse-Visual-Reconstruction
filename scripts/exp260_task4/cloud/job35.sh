# EXP262: weights per group of directions (belief10.py)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
while pgrep -f '[b]ash job3[03].sh' > /dev/null; do sleep 1; done
for m in mice1 mice2; do python -u belief10.py $m > $L/belief10_$m.log 2>&1; grep -v "common slope" $L/belief10_$m.log | cut -c1-420; done
echo finished
