# EXP256: Task 2 again with the refined order. Networks never see the Task 2 session. usage: t2final.sh chain net_tag save_suffix mice...
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2; C=$1; T=$2; S=$3; shift 3
for m in "$@"; do
  $P -u -B bnet2.py $m $T chain=$C hide=0 s5=- fold=none val=4 self=0 name=v4 n=3 > $L/bnet2_${T}_$m.log 2>&1 || exit 1
  $P -u -B bnet2.py $m $T chain=$C hide=0 s5=- fold=none name=v5 n=4 >> $L/bnet2_${T}_$m.log 2>&1 || exit 1
  $P -u -B groups2.py $m 5 $C save=$S rounds=26 even=1 d0=.5 gain=1.3 K=24 cap=.15 net=$T > $L/groups_${T}_$m.log 2>&1 || exit 2
  grep "unseen session\|best round" $L/groups_${T}_$m.log
  $P -u -B groups2.py $m 5 $C save=${S}hold hold=.1 rounds=26 even=1 d0=.5 gain=1.3 K=24 cap=.15 net=$T > $L/groups_${T}hold_$m.log 2>&1
  grep "held-out" $L/groups_${T}hold_$m.log | tail -n 1
done
