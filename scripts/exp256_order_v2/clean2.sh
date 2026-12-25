# EXP259: the leak-free image-informed networks, second part (after clean1.sh). Rehearsal of mouse 1, then the real Task 3 data of both mice with the same settings, then the larger networks.
# One graphics job at a time, finished parts are skipped, nothing is submitted. Needs only gaps_r3_* (decoder evidence of the real data, made by real4.sh) and groups_mice2_5_q.npz (Task 2 of mouse 2).
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
net() {  # rehearsal: mouse, tag, options
  m=$1; t=$2; shift 2
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet4.py $m n1h g3h $t gaps=reh img=1 "$@" > $L/arnet4_${t}_$m.log 2>&1 || { say "$t $m failed"; tail -n 4 $L/arnet4_${t}_$m.log | cut -c1-200; return; }
  say "$m $t"; $P -B argapfuse.py $m reh $t | grep "^$m" | cut -c1-230
}
real() {  # real data: mouse, Task 2 suffix, tag, options
  m=$1; s=$2; t=$3; shift 3
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet4.py $m r3 g3r $t gaps=r3 hide=0 s5=$s fill=.5 img=1 "$@" > $L/arnet4_${t}_$m.log 2>&1 || { say "$t $m failed"; tail -n 4 $L/arnet4_${t}_$m.log | cut -c1-200; return; }
  say "$m $t: $(grep step $L/arnet4_${t}_$m.log | tail -n 1 | cut -c1-150)"
}
fuse() { for x in $2; do $P -B argapfuse.py $1 reh $x | grep "^$1" | cut -c1-260; done; }
B="h=512 p=.35"
net mice1 c0 epochs=8
net mice1 cf0 ft=1200 from=c0 neg=n1hn
net mice1 cr0 epochs=8 rev=1
net mice1 crf ft=1200 from=cr0 rev=1 neg=n1hn
say "mouse 1, together"; fuse mice1 "c0,cf0,cr0,crf cf0,crf"
real mice2 _q Rc0 epochs=8
real mice2 _q Rcf0 ft=1200 from=Rc0 neg=r3
real mice2 _q Rcr0 epochs=8 rev=1
real mice2 _q Rcrf ft=1200 from=Rcr0 rev=1 neg=r3
real mice1 "" Rc0 epochs=8
real mice1 "" Rcf0 ft=1200 from=Rc0 neg=r3
real mice1 "" Rcr0 epochs=8 rev=1
real mice1 "" Rcrf ft=1200 from=Rcr0 rev=1 neg=r3
say "small networks ready for both mice, a full recipe exists"
net mice2 c2 epochs=12 seed=2 $B
net mice2 cf2 ft=1200 from=c2 neg=n1hn seed=2 $B
net mice2 cr2 epochs=10 rev=1 seed=3 $B
net mice2 crf2 ft=1200 from=cr2 rev=1 neg=n1hn seed=3 $B
say "mouse 2, together"; fuse mice2 "c0,cf0,cr0,crf cf0,crf,cf2,crf2 c0,cf0,cr0,crf,c2,cf2,cr2,crf2"
real mice2 _q Rc2 epochs=12 seed=2 $B
real mice2 _q Rcf2 ft=1200 from=Rc2 neg=r3 seed=2 $B
real mice2 _q Rcr2 epochs=10 rev=1 seed=3 $B
real mice2 _q Rcrf2 ft=1200 from=Rcr2 rev=1 neg=r3 seed=3 $B
say "done"
