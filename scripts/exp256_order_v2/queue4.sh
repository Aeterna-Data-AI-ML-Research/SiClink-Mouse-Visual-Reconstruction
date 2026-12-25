# EXP258: one queue, strictly in order, no waiting for other jobs. Finished parts are skipped, so it can be started again after a stop.
# Start it as "bash queue4.sh" with nothing else on the command line.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
L=../../runs/exp256_order_v2; P=/Users/mz/.venvs/siclink/bin/python
say() { echo "[$(date +%H:%M)] $*"; }
decode() {  # mouse, Task 2 suffix: the rehearsal decode gap by gap, with the most convincing wrong gaps of the known trials
  say "$1: decode with hard examples"
  [ -f $L/neg_n1hn_$1_4.npz ] || $P -u -B ctxdec7.py g3h .2 n1hn $1 net=h2 s5=$2 rounds=2 gaps=1 neg=1 > $L/ctx_n1hn_$1.log 2>&1
  grep "HIDDEN\|wrong gaps\|Error" $L/ctx_n1hn_$1.log | tail -n 6 | cut -c1-200
  [ -f $L/neg_n1hn_$1_4.npz ] || { tail -n 6 $L/ctx_n1hn_$1.log; exit 1; }
}
decode mice2 _n2
say "mouse 2: practise on wrong gaps, backward network"
bash arsweep.sh mice2 n1h g3h n1hg "f0 ft=1200 from=s0 neg=n1hn fill=.5" "r0 epochs=8 fill=.5 rev=1" "rf ft=1200 from=r0 rev=1 neg=n1hn fill=.5"
$P -B argapfuse.py mice2 n1hg s0,r0 | grep "^mice2"
$P -B argapfuse.py mice2 n1hg f0,rf | grep "^mice2"
$P -B assign.py mice2 n1hg f0,rf | cut -c1-300
decode mice1 ""
say "mouse 1: networks"
bash arsweep.sh mice1 n1h g3h n1hn "s0 epochs=8 fill=.5" "r0 epochs=8 fill=.5 rev=1" "f0 ft=1200 from=s0 neg=n1hn fill=.5" "rf ft=1200 from=r0 rev=1 neg=n1hn fill=.5"
$P -B assign.py mice1 n1hn f0,rf | cut -c1-300
say "done"
