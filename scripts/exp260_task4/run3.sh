# EXP260: more short-trained response models, averaged with the regression, then longer drawing runs. Waits for run2.sh. Nothing is submitted.   usage: run3.sh pid
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp260_task4
while kill -0 "$1" 2>/dev/null; do sleep 3; done
for s in 1 2 3; do
  test -f /tmp/siclink260/e_mice2_6_e10s$s.npz || $P -u enc.py mice1_1,mice2_1,mice1_6,mice2_6 epochs=10 corelr=.1 seed=$s tag=_e10s$s > $L/enc_e10s$s.log 2>&1
done
for r in "mice1 6" "mice2 6" "mice1 1" "mice2 1"; do $P mix.py $r _x _e10,_e10s1,_e10s2,_e10s3; done
$P truthll.py mice1 1 _x 2>&1 | grep "as is\|copy"; $P truthll.py mice2 1 _x 2>&1 | grep "as is\|copy"
for r in "mice1 6 0" "mice2 6 0" "mice1 1 1" "mice2 1 1"; do
  set -- $r
  $P -u dec2.py $1 $2 enc=_x fix=$3 steps=3000 tag=_c > $L/dec2_$1_$2_c.log 2>&1
  grep "OCF.*+-\|Error" $L/dec2_$1_$2_c.log
done
