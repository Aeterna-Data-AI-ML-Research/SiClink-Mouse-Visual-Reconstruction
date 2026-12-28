cd /tmp
P=/Users/mz/.venvs/siclink/bin/python
D=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp262_new
$P -B $D/shared3.py 0 60 > /tmp/shared3_a.log 2>&1 &
$P -B $D/shared3.py 80 250 > /tmp/shared3_b.log 2>&1 &
$P -B $D/shared3.py 150 250 > /tmp/shared3_c.log 2>&1 &
wait
cat /tmp/shared3_a.log /tmp/shared3_b.log /tmp/shared3_c.log
