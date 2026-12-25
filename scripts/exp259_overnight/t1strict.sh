# EXP259: strict check of Task 1: sequence without mouse 1 session 1 and mouse 2 sessions 1 and 3, then those three are named with 30% (seed: recording) of the picture evidence hidden
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp259_overnight || exit 1
P="nice -n 5 /Users/mz/.venvs/siclink/bin/python -B"
$P t1seq.py beam=24 drop=0,4,6 out=t1seq_strict 2>&1 | tail -n 3 | cut -c1-250
for r in "mice1 1" "mice2 1" "mice2 3"; do $P t1place.py $r seq=t1seq_strict hold=.3 it=5 2>&1 | grep "^  5\|settled" | cut -c1-250; done
