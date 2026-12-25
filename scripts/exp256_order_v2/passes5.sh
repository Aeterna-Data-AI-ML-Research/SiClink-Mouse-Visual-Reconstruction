# EXP259: (1) mouse 2: networks with 5 ms steps and the shared visual model, both stages, forward and backward (g0, gf0, gr0, grf). (2) mouse 1: the better passes, as for mouse 2 (half.sh, newpass.py, decoder p2, rescoring).
# Finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
net5() { m=$1; t=$2; shift 2; [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet5.py $m p2 g3h $t gaps=p2 prom=b13 fill=.25 img=1 bins=50 cross=1 "$@" > $L/arnet5_${t}_$m.log 2>&1 || { say "$t failed"; tail -n 3 $L/arnet5_${t}_$m.log | cut -c1-200; return; }
  say "$t: $(grep step $L/arnet5_${t}_$m.log | tail -n 1 | cut -c1-160)"; $P -B argapfuse.py $m p2 $t | grep "^$m" | cut -c1-200; }
fuse() { $P -B assign4.py $1 $2 reh=p2 free=t2 $4 $5 save=$3 2>&1 | grep "^$1\|Error" | cut -c1-260; }
net5 mice2 g0 epochs=8 seed=41
net5 mice2 gf0 ft=1200 from=g0 neg=n1hn seed=41
A=cf0P,crfP,cf2P,crf2P
say "four networks and gf0"; fuse mice2 $A,gf0 b17
net5 mice2 gr0 epochs=8 rev=1 seed=42
net5 mice2 grf ft=1200 from=gr0 rev=1 neg=n1hn seed=42
say "all six; without the 512 wide ones; the two new ones alone"; fuse mice2 $A,gf0,grf b18; fuse mice2 cf0P,crfP,gf0,grf b19; fuse mice2 gf0,grf b20
$P -B ocfquick.py mice2 b13 b18 b19 b20 | cut -c1-200
say "mouse 1"
bash half.sh mice1
[ -f $L/passes_t2_mice1.npz ] || $P -B ../exp259_overnight/newpass.py mice1 - halves=h0a+h1a,hr0a+hr1a save=t2 a=auto bias=0 2>&1 | grep -v Warn | cut -c1-250
[ -f $L/gaps_p2_mice1_4.npz ] || $P -u -B ctxdec7.py g3h .2 p2 mice1 net=h2 s5= rounds=2 gaps=1 start=t2 passes=0 > $L/ctx_p2_mice1.log 2>&1
grep "HIDDEN\|Error" $L/ctx_n1hn_mice1.log $L/ctx_p2_mice1.log | sed 's/.*ctx_//' | cut -c1-200
bash refill.sh mice1 p2 p2 b9 P "cf0 crf c0 cr0"
say "mouse 1: plain average, then learned weights"; fuse mice1 cf0P,crfP,c0P,cr0P b13 plain=1; fuse mice1 cf0P,crfP,c0P,cr0P b13w; fuse mice1 cf0P,crfP b13t plain=1
$P -B ocfquick.py mice1 b7c b9 b13 b13w b13t | cut -c1-200
say "done"
