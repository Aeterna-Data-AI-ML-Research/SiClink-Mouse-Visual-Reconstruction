# EXP259: networks trained on one half of the known trials, to judge the pass of the other half without favouring the places seen in training (arnet4b.py known=1).
# usage: [R=1] half.sh mouse      writes known_{h0a,h1a,hr0a,hr1a}_{mouse}.npz (R=1, real data: Rh...)
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2; m=$1
for q in "h0a half=0 seed=11" "h1a half=1 seed=11" "hr0a half=0 seed=12 rev=1" "hr1a half=1 seed=12 rev=1"; do
  set -- $q; t=$1; shift
  if [ "${R:-}" = 1 ]; then t=R$t; a="r3 g3r $t gaps=r3 hide=0"; [ $m = mice2 ] && a="$a s5=_q"; else a="n1h g3h $t gaps=reh"; fi
  [ -f $L/known_${t}_$m.npz ] || $P -u -B arnet4b.py $m $a img=1 epochs=8 fill=.5 known=1 $* > $L/arnet4_${t}_$m.log 2>&1 || { echo "$t failed"; tail -n 3 $L/arnet4_${t}_$m.log | cut -c1-200; continue; }
  echo "[$(date +%H:%M)] $m $t: $(grep step $L/arnet4_${t}_$m.log | tail -n 1 | cut -c1-200)"
done
