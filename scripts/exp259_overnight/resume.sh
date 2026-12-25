# EXP259: waits for the environment, then resumes the real decode (finished parts are skipped). Never submits.
S=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts
n=0; until /Users/mz/.venvs/siclink/bin/python -c "import torch, scipy" 2>/dev/null; do sleep 5; n=$((n + 1)); [ $n -gt 240 ] && { echo "no Python after 20 minutes"; exit 1; }; done
sleep 5
echo "Python is back $(date +%H:%M)"
bash $S/exp256_order_v2/real4.sh
