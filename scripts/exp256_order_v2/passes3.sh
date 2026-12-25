# EXP259: after the decoder of passes2.sh (gaps_p2_*). Rescoring of the four second-stage networks with the better passes, then second stages that practise only on trials their first stage never saw (from half.sh).
# Finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2; m=mice2
say() { echo "[$(date +%H:%M)] $*"; }
fuse() { $P -B assign4.py $m $1 reh=p2 free=t2 save=$2 2>&1 | grep "^$m\|Error" | cut -c1-260; }
half() { t=$1; shift; [ -f $L/argap_${t}_$m.npz ] || $P -u -B arnet4b.py $m p2 g3h $t gaps=p2 prom=b13 fill=.25 img=1 ft=1200 neg=n1hn "$@" > $L/arnet4_${t}_$m.log 2>&1 || { say "$t failed"; tail -n 3 $L/arnet4_${t}_$m.log | cut -c1-200; return; }
  say "$t: $(grep step $L/arnet4_${t}_$m.log | tail -n 1 | cut -c1-160)"; $P -B argapfuse.py $m p2 $t | grep "^$m" | cut -c1-200; }
bash refill.sh $m p2 p2 b12 P "cf0 crf cf2 crf2"
A=cf0P,crfP,cf2P,crf2P
say "matching, four networks"; fuse $A b13
$P -B ocfquick.py $m b11 b12 b13 | cut -c1-200
half hf0 from=h0a half=0 seed=31
half hrf1 from=hr1a half=1 rev=1 seed=32
say "matching with the two half networks"; fuse $A,hf0,hrf1 b14
half hf1 from=h1a half=1 seed=33
half hrf0 from=hr0a half=0 rev=1 seed=34
say "matching: four half networks alone, then all eight"; fuse hf0,hrf1,hf1,hrf0 b15; fuse $A,hf0,hrf1,hf1,hrf0 b16
$P -B ocfquick.py $m b13 b14 b15 b16 | cut -c1-200
say "done"
