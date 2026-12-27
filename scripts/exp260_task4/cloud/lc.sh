cd /workspace/siclink/scripts/exp260_task4; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
S="epochs=48 clean=1 drop=.2 wd6=1 wd=.3 w6=5 quick=1"
for q in "l25 frac=.25" "l50 frac=.5" "l75 frac=.75" "l99 frac=1"; do set -- $q; setsid nohup python -u core.py tag=$1 $S $2 > /workspace/siclink/out/core_$1.log 2>&1 < /dev/null & sleep 1; done
sleep 60; tail -qn 1 /workspace/siclink/out/core_l*.log | cut -c1-250; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
