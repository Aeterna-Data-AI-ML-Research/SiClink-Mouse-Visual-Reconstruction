# EXP260: first drawing networks: rehearsal on recording 1 of both mice. Nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp260_task4
for m in mice2 mice1; do
  $P -u dec.py $m 1 enc=_r steps=1600 bs=64 tag=_a > $L/dec_${m}_1_a.log 2>&1
  grep "OCF\|slope\|Error" $L/dec_${m}_1_a.log
done
