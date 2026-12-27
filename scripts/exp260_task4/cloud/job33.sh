# EXP262: second round of ideas about the belief (belief9.py) on the second machine
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=5 OPENBLAS_NUM_THREADS=5
while pgrep -f '[b]ash job30.sh' > /dev/null; do sleep 1; done
for m in mice1 mice2; do python -u belief9.py $m > $L/belief9_$m.log 2>&1 & done; wait
grep -hv "common slope\|part . done" $L/belief9_mice?.log | cut -c1-200
echo finished
