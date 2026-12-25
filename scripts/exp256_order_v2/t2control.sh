# EXP259: scrambled control and session 2 check for the Task 2 result, CPU
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
/Users/mz/.venvs/siclink/bin/python -B t2fuse.py mice2 3 _r3 $1; /Users/mz/.venvs/siclink/bin/python -B t2fuse.py mice2 3 _r3 $1 control=1
