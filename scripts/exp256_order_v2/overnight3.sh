# EXP259, third night script (idea 5): more networks with the second stage (training on convincing wrong gaps), mouse 2. Starts when overnight2.sh has ended. Same data, gap lists and scoring as EXP258, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2; m=mice2
say() { echo "[$(date +%H:%M)] $*"; }
for id in $(pgrep -f exp256_order_v2/overnight2.sh); do while kill -0 $id 2>/dev/null; do sleep 15; done; done
say "start"
O=s0,s1,s2,r0,f0,rf; all=$O
net() {  # tag, options
  t=$1; shift
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet.py $m n1h g3h $t gaps=reh fill=.5 "$@" > $L/arnet_${t}_$m.log 2>&1 || { say "$t failed"; tail -n 4 $L/arnet_${t}_$m.log | cut -c1-200; return; }
  say "$t ($*)"; grep step $L/arnet_${t}_$m.log | tail -n 1 | cut -c1-200
  all=$all,$t
  for x in $t $O,$t $all; do $P -B argapfuse.py $m reh $x | grep "^$m" | cut -c1-230; done
}
net f1 ft=1200 from=s1 neg=n1hn seed=1
net f2 ft=1200 from=s2 neg=n1hn seed=2 h=512 p=.35
net r2 epochs=14 rev=1 seed=2 h=512 p=.35
[ -f $L/argap_r2_$m.npz ] && net rf2 ft=1200 from=r2 rev=1 neg=n1hn seed=2 h=512 p=.35
say "second-stage networks only"; for x in f0,rf f0,f1,f2,rf f0,f1,f2,rf,rf2; do $P -B argapfuse.py $m reh $x | grep "^$m" | cut -c1-230; done
say "done"
