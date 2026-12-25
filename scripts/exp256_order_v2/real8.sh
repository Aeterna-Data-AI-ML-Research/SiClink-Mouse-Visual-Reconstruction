# EXP259: the better passes for the real Task 3 data, both mice, with the settings found in the rehearsal (old belief .5, networks .3). Makes passes_t3_*, gaps_q3_*. The rescoring and matching come after the choice of networks.
# usage: real8.sh PID-to-wait-for      Finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
while kill -0 $1 2>/dev/null; do sleep 5; done
for m in mice2 mice1; do
  s=""; [ $m = mice2 ] && s=_q
  R=1 bash half.sh $m
  [ -f $L/known_Rhr1a_$m.npz ] || { say "$m: half networks missing"; continue; }
  [ -f $L/passes_t3_$m.npz ] || $P -B ../exp259_overnight/newpass.py $m - halves=Rh0a+Rh1a,Rhr0a+Rhr1a old=r3 save=t3 a=.5 c=.3 bias=0 2>&1 | grep -v Warn | cut -c1-250
  [ -f $L/gaps_q3_${m}_4.npz ] || $P -u -B ctxdec7.py g3r 0 q3 $m net=r2 s5=$s rounds=2 gaps=1 start=t3 passes=0 > $L/ctx_q3_$m.log 2>&1
  say "$m: certainty with the old and the better passes"; for d in r3 q3; do grep "certainty \[\|Error" $L/ctx_${d}_$m.log | grep "Task 3\|Error" | tail -n 1 | cut -c1-160; done
done
say "done"
