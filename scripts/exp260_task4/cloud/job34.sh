# EXP262: Task 3 rehearsal, uncertain trials drawn with the full alignment
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
while ! python -c 'import scipy' 2> /dev/null; do sleep 3; done
for m in mice2 mice1; do python t3gpu.py $m > $L/t3gpu_$m.log 2>&1; grep "likeliest\|whole\|Error" $L/t3gpu_$m.log | cut -c1-330; done
echo finished
