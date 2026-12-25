# EXP259, first night script: which additions of arnet2.py help on the hidden trials? One graphics job at a time, finished parts are skipped, nothing is submitted.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
say() { echo "[$(date +%H:%M)] $*"; }
n=0; while [ ! -f $L/ctx_r4_mice1_4.npy ]; do sleep 10; n=$((n + 1)); [ $n -gt 1080 ] && { say "the real decode did not finish in three hours"; exit 1; }; done
sleep 30
judge() { for m in mice2 mice1; do [ -f $L/argap_$1_$m.npz ] && $P -B argapfuse.py $m reh $1 | grep "^$m"; done; }
net() {  # tag, mice, options
  t=$1; m=$2; shift 2
  [ -f $L/arnet2_${t}_${m##*,}.pt ] || $P -u -B arnet2.py $m n1h g3h $t gaps=reh "$@" > $L/arnet2_$t.log 2>&1 || { say "$t failed"; tail -n 4 $L/arnet2_$t.log | cut -c1-200; return; }
  say "$t ($*)"; grep "step" $L/arnet2_$t.log | tail -n 1 | cut -c1-230; judge $t
}
net v0 mice2 epochs=8 shape=1
net j0 mice2,mice1 epochs=8
net jv mice2,mice1 epochs=8 shape=1
net jp mice2,mice1 epochs=8 shape=1 prom=a6 promote=.9
net jb mice2,mice1 epochs=8 shape=1 h=512 p=.35 seed=1
say "Task 2 rehearsal, mouse 2 session 3"
[ -f $L/argt2_q0_mice2_3.npz ] || $P -u -B arnet2.py mice2 r2 g3r q0 gaps=reh hide=0 fill=0 query=3 qfile=_r3 qthr=.8 epochs=8 > $L/arnet2_q0.log 2>&1 || tail -n 4 $L/arnet2_q0.log
$P -B t2fuse.py mice2 3 _r3 q0
say "together with the six and four networks of EXP258"
O2=s0,s1,s2,r0,f0,rf; O1=s0,r0,f0,rf
for x in v0 j0 jv jp jb jv,jp,jb; do echo "+ $x"; $P -B argapfuse.py mice2 reh $O2,$x | grep "^mice2" | sed 's/.*: right/   mouse 2 right/'; [ $x = v0 ] || $P -B argapfuse.py mice1 reh $O1,$x | grep "^mice1" | sed 's/.*: right/   mouse 1 right/'; done
say "done"
