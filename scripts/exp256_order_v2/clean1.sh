# EXP259: the image-informed networks again, with image models that never saw the hidden trials (the first run, overnight4.sh and overnight5.sh, had a leak; its files are in runs/exp256_order_v2/leaky_exp259).
# Rehearsal, mouse 2 first. One graphics job at a time, finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
net() {  # mouse, tag, options
  m=$1; t=$2; shift 2
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet4.py $m n1h g3h $t gaps=reh img=1 "$@" > $L/arnet4_${t}_$m.log 2>&1 || { say "$t $m failed"; tail -n 4 $L/arnet4_${t}_$m.log | cut -c1-200; return; }
  say "$m $t ($*)"; grep step $L/arnet4_${t}_$m.log | tail -n 1 | cut -c1-200
  $P -B argapfuse.py $m reh $t | grep "^$m" | cut -c1-230
}
fuse() { for x in $2; do $P -B argapfuse.py $1 reh $x | grep "^$1" | cut -c1-240; done; }
net mice2 c0 epochs=8
net mice2 cf0 ft=1200 from=c0 neg=n1hn
net mice2 cr0 epochs=8 rev=1
net mice2 crf ft=1200 from=cr0 rev=1 neg=n1hn
say "mouse 2, together"; fuse mice2 "s0,s1,s2,r0,f0,rf c0,cf0,cr0,crf cf0,crf s0,s1,s2,r0,f0,rf,c0,cf0,cr0,crf"
net mice2 cg0 ft=600 from=c0 neg=n1hn only3=1
say "second stage on repeat 3 only: compare cg0 with cf0"
say "done"
