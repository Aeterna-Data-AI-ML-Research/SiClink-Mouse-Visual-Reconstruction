# EXP259, second night script: Task 1 trials as extra training data, then pairs of neighbouring open gaps. Starts when overnight1.sh has ended. One graphics job at a time, finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
for id in $(pgrep -f exp256_order_v2/overnight1.sh); do while kill -0 $id 2>/dev/null; do sleep 15; done; done
say "start"
O2=s0,s1,s2,r0,f0,rf; O1=s0,r0,f0,rf
for m in mice2 mice1; do
  [ $m = mice2 ] && O=$O2 || O=$O1
  [ -f $L/arnet3_a0_$m.pt ] || $P -u -B arnet3.py $m n1h g3h a0 gaps=reh epochs=8 t1=1 > $L/arnet3_a0_$m.log 2>&1 || { say "a0 $m failed"; tail -n 4 $L/arnet3_a0_$m.log | cut -c1-200; continue; }
  say "a0 $m (Task 1 trials as training data)"; grep step $L/arnet3_a0_$m.log | tail -n 1 | cut -c1-230
  for t in s0 a0 $O $O,a0; do echo "   $t"; $P -B argapfuse.py $m reh $t | grep "^$m" | cut -c1-230; done
done
for m in mice2 mice1; do
  [ $m = mice2 ] && O=$O2 || O=$O1
  for t in jv:shape j0; do n=${t%%:*}
    [ -f $L/arnet2_${n}_$m.pt ] || { say "$n $m is missing"; continue; }
    [ -f $L/arpair_${n}_$m.npz ] || $P -u -B arpair.py $m n1h g3h $t belief=a6 gaps=reh > $L/arpair_${n}_$m.log 2>&1 || { say "pairs $n $m failed"; tail -n 4 $L/arpair_${n}_$m.log | cut -c1-200; }
  done
  [ -f $L/arpair_jv_$m.npz ] && [ -f $L/arpair_j0_$m.npz ] || continue
  say "pairs $m"; $P -B arbp.py $m reh $O,jv,j0 jv,j0 a6 | tail -n 6 | cut -c1-240
  say "pairs $m, scrambled control"; $P -B arbp.py $m reh $O,jv,j0 jv,j0 a6 control=1 | tail -n 6 | cut -c1-240
done
say "done"
