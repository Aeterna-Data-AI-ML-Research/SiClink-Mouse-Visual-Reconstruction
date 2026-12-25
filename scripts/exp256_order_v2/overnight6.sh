# EXP259, sixth script. First a test: is the second stage better when it practises on trials the first stage has not seen (half=)? Then the extra networks of overnight5.sh for the real data (real6 part).
# One graphics job at a time, finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
net() {  # mouse, tag, options
  m=$1; t=$2; shift 2
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet4.py $m n1h g3h $t gaps=reh img=1 "$@" > $L/arnet4_${t}_$m.log 2>&1 || { say "$t $m failed"; tail -n 4 $L/arnet4_${t}_$m.log | cut -c1-200; return; }
  say "$m $t ($*)"; grep step $L/arnet4_${t}_$m.log | tail -n 1 | cut -c1-200
  $P -B argapfuse.py $m reh $t | grep "^$m" | cut -c1-230
}
real() {  # mouse, Task 2 suffix, tag, options
  m=$1; s=$2; t=$3; shift 3
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet4.py $m r3 g3r $t gaps=r3 hide=0 s5=$s fill=.5 img=1 "$@" > $L/arnet4_${t}_$m.log 2>&1 || { say "$t failed"; tail -n 5 $L/arnet4_${t}_$m.log | cut -c1-200; return; }
  say "real $m $t: $(grep 'step' $L/arnet4_${t}_$m.log | tail -n 1 | cut -c1-170)"
}
net mice2 x0 epochs=8 half=0
net mice2 xf0 ft=1200 from=x0 neg=n1hn half=0
net mice2 x1 epochs=8 half=1 seed=1
net mice2 xf1 ft=1200 from=x1 neg=n1hn half=1 seed=1
say "cross-fitted second stage"; for x in xf0,xf1 if0,irf,if2,irf2,if3,xf0,xf1; do $P -B argapfuse.py mice2 reh $x | grep "^mice2" | cut -c1-240; done
real mice2 _q Rir2 epochs=10 rev=1 seed=3 h=512 p=.35
real mice2 _q Rirf2 ft=1200 from=Rir2 rev=1 neg=r3 seed=3 h=512 p=.35
real mice2 _q Ri3 epochs=8 seed=4 p=.35 h=400
real mice2 _q Rif3 ft=1200 from=Ri3 neg=r3 seed=4 p=.35 h=400
real mice1 "" Ri2 epochs=10 seed=2 h=512 p=.35
real mice1 "" Rif2 ft=1200 from=Ri2 neg=r3 seed=2 h=512 p=.35
real mice1 "" Rir2 epochs=10 rev=1 seed=3 h=512 p=.35
real mice1 "" Rirf2 ft=1200 from=Rir2 rev=1 neg=r3 seed=3 h=512 p=.35
say "done"
