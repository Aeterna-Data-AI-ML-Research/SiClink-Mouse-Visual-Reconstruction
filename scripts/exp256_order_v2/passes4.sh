# EXP259: networks with new information, first stage only, each against the same network without it: d0 = c0 + the shared visual model in the image input, e0 = c0 with 5 ms steps.
# usage: passes4.sh PID-to-wait-for      Finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2; m=mice2
while kill -0 $1 2>/dev/null; do sleep 5; done
say() { echo "[$(date +%H:%M)] $*"; }
net5() { t=$1; shift; [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet5.py $m p2 g3h $t gaps=p2 prom=b13 fill=.25 img=1 epochs=8 "$@" > $L/arnet5_${t}_$m.log 2>&1 || { say "$t failed"; tail -n 3 $L/arnet5_${t}_$m.log | cut -c1-200; return; }
  say "$t: $(grep step $L/arnet5_${t}_$m.log | tail -n 1 | cut -c1-160)"; $P -B argapfuse.py $m p2 $t | grep "^$m" | cut -c1-200; }
bash refill.sh $m p2 p2 b13 P "c0"
net5 n0 seed=0
net5 d0 cross=1 seed=0
net5 e0 bins=50 seed=0
say "added to the four networks: n0 (nothing new, control), d0, e0, d0 and e0"
for x in n0 d0 e0 d0,e0; do $P -B assign4.py $m cf0P,crfP,cf2P,crf2P,$x reh=p2 free=t2 2>&1 | grep "^$m\|Error" | cut -c1-260; done
say "done"
