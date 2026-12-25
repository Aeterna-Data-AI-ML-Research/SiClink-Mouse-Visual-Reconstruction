# EXP259: succession test for every recording as soon as its scores exist, then the comparison
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
D=../../runs/exp259_overnight; P=/Users/mz/.venvs/siclink/bin/python
for m in mice1 mice2; do for j in 1 2 3 4; do
  n=0; while [ ! -f $D/t1S_${m}_$j.npz ]; do sleep 5; n=$((n + 1)); [ $n -gt 240 ] && { echo "no scores for $m $j"; exit 1; }; done
  sleep 6
  [ -f $D/t1K_${m}_$j.npz ] || nice -n 10 $P -B ../exp259_overnight/t1links2.py $m $j
done; done
$P -B ../exp259_overnight/t1links2.py compare
