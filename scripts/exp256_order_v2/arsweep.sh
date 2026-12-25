# EXP258: train versions of arnet.py one after the other and judge each. usage: arsweep.sh mouse decode chain gaps "tag opts" "tag opts" ...
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2; M=$1; D=$2; C=$3; GP=$4; shift 4; ALL=""
for v in "$@"; do
  set -- $v; T=$1; shift
  [ -f $L/argap_${T}_$M.npz ] || $P -u -B arnet.py $M $D $C $T gaps=$GP "$@" > $L/arnet_${T}_$M.log 2>&1 || { tail -n 4 $L/arnet_${T}_$M.log; continue; }
  grep "step\|loaded" $L/arnet_${T}_$M.log | tail -n 1 | cut -c1-160; ALL="$ALL $T"
  $P -B argapfuse.py $M $GP $T | grep "^$M"
done
