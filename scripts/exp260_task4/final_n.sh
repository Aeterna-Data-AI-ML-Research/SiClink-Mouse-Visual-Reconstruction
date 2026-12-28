# EXP262: the 600 real shapes with both extra evidences (realev.py), official alignment and longer drawing. Runs on the Mac only, from the copy on the internal disk.
# usage: final_n.sh out temp_mice1 temp_mice2 steps n starts        (needs evreal_n_{mouse}.npy and the start drawings of dec2.py in /tmp/siclink260)
cd /tmp/siclink262/scripts/exp260_task4 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; K=1,1,1,.5,.05,.1,.1,.1,0,0; D=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/runs/exp262/final; mkdir -p $D
OUT=$1; T1=$2; T2=$3; STEPS=$4; N=$5; ST=$6
for m in mice2 mice1; do
  t=$T2; [ $m = mice1 ] && t=$T1; L=/tmp/siclink262/final_${OUT}_$m.log
  $P -B mbr.py $m _GX poolx $K $ST temp=$t steps=$STEPS n=$N lr=.4 full=1 fresh=10 rep=20 oof=oofg evfile=n test=1 out=_$OUT > $L 2>&1
  tail -n 1 $L | cut -c1-420; cp /tmp/siclink260/final_${m}_$OUT.npz $D/
done
