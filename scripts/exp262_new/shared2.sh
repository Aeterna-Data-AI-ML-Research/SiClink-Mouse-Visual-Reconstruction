cd /tmp
P=/Users/mz/.venvs/siclink/bin/python
D=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp262_new
for m in mice1 mice2; do
  $P -B $D/shared2.py $m 0 250 > /tmp/shared2_${m}_a.log 2>&1 &
  $P -B $D/shared2.py $m 80 250 > /tmp/shared2_${m}_b.log 2>&1 &
done
wait
cat /tmp/shared2_mice1_a.log /tmp/shared2_mice1_b.log /tmp/shared2_mice2_a.log /tmp/shared2_mice2_b.log
