cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
for m in mice1 mice2; do for j in 1 2 3 4; do [ -f ../../runs/exp259_overnight/t1S_${m}_$j.npz ] || VECLIB_MAXIMUM_THREADS=2 nice -n 10 /Users/mz/.venvs/siclink/bin/python -B ../exp259_overnight/t1score.py $m $j; done; done
