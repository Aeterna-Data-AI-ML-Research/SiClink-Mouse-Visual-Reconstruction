# EXP262: uncertain Task 3 trials of the rehearsal drawn with the full alignment. usage: t3full.sh mouse decode
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2
/Users/mz/.venvs/siclink/bin/python -B t3draw.py $1 $2 n=192 full=1 steps=60 > /tmp/t3full_$1.log 2>&1
echo finished >> /tmp/t3full_$1.log
