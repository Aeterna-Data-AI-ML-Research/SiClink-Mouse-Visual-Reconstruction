# EXP262: the 600 real shapes, wider practice set (widepool.py), extra evidence (realev.py, weights per mouse), official alignment and longer drawing. Runs on the Mac only, from the copy on the internal disk.
# usage: final_w.sh mouse out temp steps n starts pool enc kinds evfile
cd /tmp/siclink262/scripts/exp260_task4 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; D=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/final; mkdir -p $D
m=$1; OUT=$2; L=/tmp/siclink262/final_${OUT}_$m.log; EV=""; [ -n "${10}" ] && EV="evfile=${10}"
$P -B mbr.py $m $8 $7 $9 $6 temp=$3 steps=$4 n=$5 lr=.4 full=1 fresh=10 rep=20 oof=oofg $EV test=1 out=_$OUT > $L 2>&1
tail -n 1 $L | cut -c1-420; cp /tmp/siclink260/final_${m}_$OUT.npz $D/
