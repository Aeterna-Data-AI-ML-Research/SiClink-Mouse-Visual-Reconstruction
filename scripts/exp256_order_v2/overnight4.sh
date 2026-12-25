# EXP259, fourth night script: the full set of networks that also see the image-predicted response (arnet4.py img=1). Same types as EXP258: forward, larger, backward, and the second stage on both.
# Replaces the rest of overnight2.sh and overnight3.sh. One graphics job at a time, finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
for id in $(pgrep -f "arnet[34].py"); do while kill -0 $id 2>/dev/null; do sleep 5; done; done
say "start"
net() {  # mouse, tag, options
  m=$1; t=$2; shift 2
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet4.py $m n1h g3h $t gaps=reh img=1 "$@" > $L/arnet4_${t}_$m.log 2>&1 || { say "$t $m failed"; tail -n 4 $L/arnet4_${t}_$m.log | cut -c1-200; return; }
  say "$m $t ($*)"; grep step $L/arnet4_${t}_$m.log | tail -n 1 | cut -c1-200
  $P -B argapfuse.py $m reh $t | grep "^$m" | cut -c1-230
}
fuse() { for x in $2; do $P -B argapfuse.py $1 reh $x | grep "^$1" | cut -c1-240; done; }
net mice2 i0 epochs=8
net mice2 if0 ft=1200 from=i0 neg=n1hn
net mice2 ir0 epochs=8 rev=1
net mice2 irf ft=1200 from=ir0 rev=1 neg=n1hn
say "mouse 2, together"; fuse mice2 "i0,if0,ir0,irf s0,s1,s2,r0,f0,rf,i0,if0,ir0,irf"
net mice1 i0 epochs=8
net mice1 if0 ft=1200 from=i0 neg=n1hn
net mice1 ir0 epochs=8 rev=1
net mice1 irf ft=1200 from=ir0 rev=1 neg=n1hn
say "mouse 1, together"; fuse mice1 "s0,r0,f0,rf i0,if0,ir0,irf s0,r0,f0,rf,i0,if0,ir0,irf"
net mice2 i2 epochs=12 seed=2 h=512 p=.35
net mice2 if2 ft=1200 from=i2 neg=n1hn seed=2 h=512 p=.35
say "mouse 2, with the larger ones"; fuse mice2 "i0,if0,ir0,irf,i2,if2 s0,s1,s2,r0,f0,rf,i0,if0,ir0,irf,i2,if2"
say "done"
