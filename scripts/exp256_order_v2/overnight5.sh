# EXP259, fifth night script: more independent second-stage networks (rehearsal), then a longer second stage as a test. Starts when real5.sh has ended. Finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
for id in $(pgrep -f exp256_order_v2/real5.sh); do while kill -0 $id 2>/dev/null; do sleep 15; done; done
say "start"
net() {  # mouse, tag, options
  m=$1; t=$2; shift 2
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet4.py $m n1h g3h $t gaps=reh img=1 "$@" > $L/arnet4_${t}_$m.log 2>&1 || { say "$t $m failed"; tail -n 4 $L/arnet4_${t}_$m.log | cut -c1-200; return; }
  say "$m $t ($*)"; grep step $L/arnet4_${t}_$m.log | tail -n 1 | cut -c1-200
  $P -B argapfuse.py $m reh $t | grep "^$m" | cut -c1-230
}
fuse() { for x in $2; do $P -B argapfuse.py $1 reh $x | grep "^$1" | cut -c1-240; done; }
net mice2 ir2 epochs=10 rev=1 seed=3 h=512 p=.35
net mice2 irf2 ft=1200 from=ir2 rev=1 neg=n1hn seed=3 h=512 p=.35
net mice2 i3 epochs=8 seed=4 p=.35 h=400
net mice2 if3 ft=1200 from=i3 neg=n1hn seed=4 p=.35 h=400
say "mouse 2, second stage only"; fuse mice2 "if0,irf,if2,irf2 if0,irf,if2,irf2,if3"
net mice1 i2 epochs=10 seed=2 h=512 p=.35
net mice1 if2 ft=1200 from=i2 neg=n1hn seed=2 h=512 p=.35
net mice1 ir2 epochs=10 rev=1 seed=3 h=512 p=.35
net mice1 irf2 ft=1200 from=ir2 rev=1 neg=n1hn seed=3 h=512 p=.35
say "mouse 1, second stage only, then everything"; fuse mice1 "if0,irf,if2 if0,irf,if2,irf2 i0,if0,ir0,irf,i2,if2,ir2,irf2"
net mice2 if0L ft=3000 from=i0 neg=n1hn seed=6
say "mouse 2, longer second stage"; fuse mice2 "if0L if0L,irf,if2,irf2,if3"
say "done"
