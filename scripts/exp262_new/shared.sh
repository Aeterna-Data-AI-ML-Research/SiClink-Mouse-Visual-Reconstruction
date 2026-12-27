cd /tmp
P=/Users/mz/.venvs/siclink/bin/python
D=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp262_new
$P -B $D/shared.py mice1 > /tmp/shared_mice1.log 2>&1 &
$P -B $D/shared.py mice2 > /tmp/shared_mice2.log 2>&1 &
wait
cat /tmp/shared_mice1.log /tmp/shared_mice2.log
