# EXP258 queue after the second-stage training of mouse 2 (marker argap_f1_mice2.npz): backward network, its second stage, then the same for mouse 1.
# Waits for a file, never for a command line: two waiting shells can match each other's text and hang.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
L=../../runs/exp256_order_v2; P=/Users/mz/.venvs/siclink/bin/python
say() { echo "[$(date +%H:%M)] $*"; }
n=0
while [ ! -f $L/argap_f1_mice2.npz ]; do sleep 5; n=$((n + 1)); [ $n -gt 720 ] && { say "mouse 2's queue did not finish within an hour"; exit 1; }; done
sleep 15
say "mouse 2, backward network"
bash arsweep.sh mice2 n1h g3h n1hg "r0 epochs=8 fill=.5 rev=1" "rf ft=1200 from=r0 rev=1 neg=n1hn fill=.5 epochs=1"
$P -B argapfuse.py mice2 n1hg s0,r0 | grep "^mice2"
$P -B argapfuse.py mice2 n1hg f1,rf | grep "^mice2"
say "mouse 1, decode"
[ -f $L/neg_n1hn_mice1_4.npz ] || $P -u -B ctxdec7.py g3h .2 n1hn mice1 net=h2 s5= rounds=2 gaps=1 neg=1 > $L/ctx_n1hn_mice1.log 2>&1
grep "HIDDEN\|Error" $L/ctx_n1hn_mice1.log | tail -n 2 | cut -c1-200
[ -f $L/neg_n1hn_mice1_4.npz ] || { tail -n 6 $L/ctx_n1hn_mice1.log; exit 1; }
say "mouse 1, networks"
bash arsweep.sh mice1 n1h g3h n1hn "s0 epochs=8 fill=.5" "r0 epochs=8 fill=.5 rev=1" "f0 ft=1200 from=s0 neg=n1hn fill=.5 epochs=1" "rf ft=1200 from=r0 rev=1 neg=n1hn fill=.5 epochs=1"
$P -B assign.py mice1 n1hn f0,rf | cut -c1-330
say "done"
