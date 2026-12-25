# EXP260: drawing networks for the new session (both mice), then the rehearsal. Nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp260_task4
$P ridge.py mice1 6 > $L/ridge_m16.log 2>&1; $P ridge.py mice2 6 > $L/ridge_m26.log 2>&1
grep "chosen" $L/ridge_m16.log $L/ridge_m26.log
for r in "mice1 6 0" "mice2 6 0" "mice1 1 1" "mice2 1 1"; do
  set -- $r
  $P -u dec2.py $1 $2 fix=$3 steps=2000 tag=_b > $L/dec2_$1_$2_b.log 2>&1
  grep "OCF.*+-\|Error" $L/dec2_$1_$2_b.log
done
