cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
$P -u -B vec6.py h6 f6 0 > $L/vec_f6.log 2>&1
$P -u -B joint2.py f6 7 t1 prior=r2 warm=h6 > $L/joint_t1.log 2>&1
tail -n 1 $L/joint_t1.log
