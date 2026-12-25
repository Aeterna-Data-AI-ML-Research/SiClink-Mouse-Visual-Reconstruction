cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
echo "== rehearsal, generation 2"; bash gen.sh g3h .2 h2 ,_n2 n1h g4h || exit 1
/Users/mz/.venvs/siclink/bin/python t3score.py n1h | cut -c1-150
echo "== real data, generation 1"; bash gen.sh t1 0 r1 ,_n2 r1 g2r || exit 1
