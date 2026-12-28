# EXP262: the 600 real shapes from belief samples drawn before (exp262_new/post.py), official alignment, longer drawing. Runs on the Mac only, from the copy on the internal disk.
# The small practice set named here is not used for the drawing: the samples in states_* already hold the belief over the full set; it only keeps the memory small.
# usage: final_s.sh mouse out states temp steps n starts
cd /tmp/siclink262/scripts/exp260_task4 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; D=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/final; mkdir -p $D
m=$1; OUT=$2; L=/tmp/siclink262/final_${OUT}_$m.log
$P -B mbr.py $m _AB pool 1,1,1,.5,0,0,0,0,0,0 $7 temp=$4 steps=$5 n=$6 lr=.4 full=1 fresh=10 rep=20 oof=oofg states=$3 test=1 out=_$OUT > $L 2>&1
tail -n 1 $L | cut -c1-420; cp /tmp/siclink260/final_${m}_$OUT.npz $D/
