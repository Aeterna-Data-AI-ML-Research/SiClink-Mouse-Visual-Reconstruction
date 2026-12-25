# EXP258: after mouse 2's runs, decode mouse 1's rehearsal gap by gap and test the spike-prediction network on it.
# Waits for the marker file of the earlier queue, never for a command line: two waiting shells can match each other's text and hang.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
L=../../runs/exp256_order_v2; P=/Users/mz/.venvs/siclink/bin/python
n=0
while [ ! -f $L/argap_f1_mice2.npz ]; do
  sleep 5; n=$((n + 1))
  [ $n -gt 720 ] && { echo "mouse 2's queue did not finish within an hour"; exit 1; }
done
sleep 20
$P -u -B ctxdec7.py g3h .2 n1hn mice1 net=h2 s5= rounds=2 gaps=1 neg=1 > $L/ctx_n1hn_mice1.log 2>&1
grep "HIDDEN\|wrong gaps\|Error" $L/ctx_n1hn_mice1.log | cut -c1-200
[ -f $L/gaps_n1hn_mice1_4.npz ] || { tail -n 6 $L/ctx_n1hn_mice1.log; exit 1; }
bash arsweep.sh mice1 n1h g3h n1hn "s0 epochs=8 fill=.5"
$P -B assign.py mice1 n1hn s0 | cut -c1-330
