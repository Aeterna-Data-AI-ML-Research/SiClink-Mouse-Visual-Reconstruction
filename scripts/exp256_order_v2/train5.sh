cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
$P -u -B nce5.py mice1 2600 A 0 6 1024 .3 50 256 0 > $L/n5A_1.log 2>&1 &
$P -u -B nce5.py mice2 2600 A 0 6 1024 .3 50 256 0 > $L/n5A_2.log 2>&1 &
wait
$P -u -B nce5.py mice1 1800 L 0 6 1024 .35 50 256 50 > $L/n5L_1.log 2>&1 &
$P -u -B nce5.py mice2 1800 L 0 6 1024 .35 50 256 50 > $L/n5L_2.log 2>&1 &
wait
tail -n 1 $L/n5A_1.log; tail -n 1 $L/n5A_2.log; tail -n 1 $L/n5L_1.log; tail -n 1 $L/n5L_2.log
