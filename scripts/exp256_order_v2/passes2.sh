# EXP259: rehearsal of mouse 2 with the passes judged by the networks. Steps: passes (newpass.py) -> decoder -> rescoring with the trained networks -> matching -> official OCF -> two new networks.
# usage: passes2.sh PID-to-wait-for       Finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2; m=mice2
say() { echo "[$(date +%H:%M)] $*"; }
trap 'pkill -CONT -f "arnet4.py mice" 2>/dev/null' EXIT
while kill -0 $1 2>/dev/null; do sleep 5; done
[ -f $L/known_hr1a_$m.npz ] || { say "half networks missing"; exit 1; }
[ -f $L/passes_t2_$m.npz ] || $P -B ../exp259_overnight/newpass.py $m - halves=h0a+h1a,hr0a+hr1a save=t2 a=auto bias=0 2>&1 | grep -v Warn | cut -c1-250
if [ ! -f $L/gaps_p2_${m}_4.npz ]; then
  pkill -STOP -f "arnet4.py mice"
  $P -u -B ctxdec7.py g3h .2 p2 $m net=h2 s5=_n2 rounds=2 gaps=1 start=t2 passes=0 > $L/ctx_p2_$m.log 2>&1
  pkill -CONT -f "arnet4.py mice"
fi
say "decoder"; grep "HIDDEN\|Error" $L/ctx_p2_$m.log | tail -n 1 | cut -c1-200
[ -f $L/gaps_p2_${m}_4.npz ] || exit 1
bash refill.sh $m p2 p2 b12 P "cf0 crf cf2 f0 rf"
N=cf0P,crfP,cf2P,f0P,rfP
say "matching, five networks"; $P -B assign4.py $m $N reh=p2 free=t2 save=b13 2>&1 | grep "^$m\|Error" | cut -c1-260
$P -B ocfquick.py $m b11 b12 b13 | cut -c1-200
bash refill.sh $m p2 p2 b13 P "c0 cr0 c2 s0 s1 s2 r0"
say "matching, twelve networks"; $P -B assign4.py $m $N,c0P,cr0P,c2P,s0P,s1P,s2P,r0P reh=p2 free=t2 save=b14 2>&1 | grep "^$m\|Error" | cut -c1-260
$P -B ocfquick.py $m b11 b13 b14 | cut -c1-200
net5() { t=$1; shift; [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet5.py $m p2 g3h $t gaps=p2 prom=b14 fill=.25 img=1 epochs=8 "$@" > $L/arnet5_${t}_$m.log 2>&1 || { say "$t failed"; tail -n 3 $L/arnet5_${t}_$m.log | cut -c1-200; return; }
  say "$t: $(grep step $L/arnet5_${t}_$m.log | tail -n 1 | cut -c1-160)"; $P -B argapfuse.py $m p2 $t | grep "^$m" | cut -c1-200; }
net5 d0 cross=1 seed=21
net5 e0 bins=50 seed=22
say "with the picture model, with 5 ms steps, with both"
for x in d0 e0 d0,e0; do $P -B assign4.py $m $N,c0P,cr0P,c2P,s0P,s1P,s2P,r0P,$x reh=p2 free=t2 save=b15_${x%%,*} 2>&1 | grep "^$m\|Error" | cut -c1-260; done
say "done"
