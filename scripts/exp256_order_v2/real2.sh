# EXP259: the uncertain groups of the real Task 2 looked at again with a spike-prediction network. Same settings as the rehearsal q0 (overnight1.sh). Run only after t2control.sh q0 has shown a gain and an empty control.
# usage: real2.sh a,b [mice]      weights from the rehearsal. Reads groups_mice1_5 and groups_mice2_5_n3 (submitted), writes groups_*_5_q.npz. Nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
[ -n "$1" ] || { echo "weights are missing"; exit 1; }
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
for m in ${2:-mice2}; do   # mouse 1 has 3 uncertain groups, not worth a network
  [ $m = mice2 ] && s=_n3 || s=
  [ -f $L/argt2_q5_${m}_5.npz ] || $P -u -B arnet2.py $m r4 g3r q5 gaps=r3 hide=0 fill=0 query=5 qfile=$s qthr=.8 epochs=8 > $L/arnet2_q5_$m.log 2>&1 || { tail -n 4 $L/arnet2_q5_$m.log | cut -c1-200; continue; }
  $P -B t2fuse.py $m 5 "$s" q5 fixed=$1 save=_q
done
