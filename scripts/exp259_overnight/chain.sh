# EXP259: waits for the environment, then the chain test for the shared Task 1 order (processor only)
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp259_overnight || exit 1
n=0; until /Users/mz/.venvs/siclink/bin/python -c "import torch, scipy" 2>/dev/null; do sleep 5; n=$((n + 1)); [ $n -gt 240 ] && exit 1; done
sleep 8
/Users/mz/.venvs/siclink/bin/python -B t1chain.py test steps=12 keep=3
