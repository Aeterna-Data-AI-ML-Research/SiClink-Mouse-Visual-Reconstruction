# EXP259: the networks with 5 ms steps and the shared visual model on the REAL data of mouse 2 (rehearsed as b18: +0.60 +- 0.41 against b13), then the rehearsal of the same for mouse 1. One network at a time, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
net() { how=$1; m=$2; t=$3; shift 3
  if [ $how = real ]; then a="q3 g3r $t gaps=q3 hide=0"; [ $m = mice2 ] && a="$a prom=f2 s5=_q" || a="$a prom=f1 s5="; else a="p2 g3h $t gaps=p2 prom=b13"; fi
  [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet5.py $m $a fill=.25 img=1 bins=50 cross=1 "$@" > $L/arnet5_${t}_$m.log 2>&1 || { say "$m $t failed"; tail -n 3 $L/arnet5_${t}_$m.log | cut -c1-200; return; }
  say "$m $t: $(grep step $L/arnet5_${t}_$m.log | tail -n 1 | cut -c1-160)"; }
net real mice2 Rg0 epochs=8 seed=41
net real mice2 Rgf0 ft=1200 from=Rg0 neg=r3 seed=41
net real mice2 Rgr0 epochs=8 rev=1 seed=42
net real mice2 Rgrf ft=1200 from=Rgr0 rev=1 neg=r3 seed=42
$P -B assign4.py mice2 cf0P,crfP,cf2P,crf2P,gf0,grf reh=p2 free=t2 real=Rcf0P,RcrfP,Rcf2P,Rcrf2P,Rgf0,Rgrf gaps=q3 rfree=t3 save=f3 2>&1 | grep "^mice\|real\|saved\|Error" | cut -c1-220
say "mouse 2 real data decoded with six networks (f3)"
net reh mice1 g0 epochs=8 seed=41
net reh mice1 gf0 ft=1200 from=g0 neg=n1hn seed=41
net reh mice1 gr0 epochs=8 rev=1 seed=42
net reh mice1 grf ft=1200 from=gr0 rev=1 neg=n1hn seed=42
A=cf0P,crfP,c0P,cr0P
$P -B assign4.py mice1 $A,gf0,grf reh=p2 free=t2 plain=1 save=b18 2>&1 | grep "^mice\|Error" | cut -c1-260
$P -B ocfquick.py mice1 b13 b18 | cut -c1-220
say "mouse 1 rehearsal done"
