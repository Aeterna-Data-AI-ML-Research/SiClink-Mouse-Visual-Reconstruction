# EXP259: Task 1, every mouse 2 recording named from a sequence that was built without it. First with 30% of the picture evidence hidden (honest accuracy), then with all of it (the answers).
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp259_overnight || exit 1
P="nice -n 5 /Users/mz/.venvs/siclink/bin/python -B"; D=../../runs/exp259_overnight
for j in 1 2 3 4; do r=$((j + 3))
  [ -f $D/t1seq_no$r.npz ] || $P t1seq.py beam=24 drop=$r out=t1seq_no$r 2>&1 | grep "^sequence\|Error" | cut -c1-160
  [ -f $D/t1seq_no${r}b.npz ] || $P t1repair.py seq=t1seq_no$r out=t1seq_no${r}b rounds=6 thr=2.5 drop=$r 2>&1 | grep "^final\|Error" | cut -c1-120
  echo "mouse 2 session $j, 30% hidden: $($P t1place.py mice2 $j seq=t1seq_no${r}b hold=.3 it=14 2>&1 | grep '^  14:' | cut -c1-240)"
  echo "mouse 2 session $j, answers:    $($P t1place.py mice2 $j seq=t1seq_no${r}b it=14 save=1 out=t1loo 2>&1 | grep '^  14:' | cut -c1-240)"
done
