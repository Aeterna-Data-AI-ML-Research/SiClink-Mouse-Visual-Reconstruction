# EXP259: after the succession test (one heavy CPU job at a time): Task 1 in small form, then the map from the other recordings
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp259_overnight || exit 1
D=../../runs/exp259_overnight; P="nice -n 10 /Users/mz/.venvs/siclink/bin/python -u -B"
n=0; while [ ! -f $D/t1K_mice2_4.npz ]; do sleep 10; n=$((n + 1)); [ $n -gt 360 ] && break; done
sleep 30
for m in mice1 mice2; do [ -f $D/t1compact_$m.npz ] || VECLIB_MAXIMUM_THREADS=3 $P t1compact.py $m > $D/t1compact_$m.log 2>&1 || tail -n 4 $D/t1compact_$m.log; done
VECLIB_MAXIMUM_THREADS=3 $P t1map.py save=1 2>&1 | tee $D/t1map.log
