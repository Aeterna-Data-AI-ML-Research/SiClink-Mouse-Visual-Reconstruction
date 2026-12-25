# EXP259: short trial of every option of arnet2.py. The numbers mean nothing, it only has to run.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
run() { t=$1; shift; $P -u -B arnet2.py "$@" > $L/smoke_$t.log 2>&1 && echo "$t ok: $(tail -n 1 $L/smoke_$t.log | cut -c1-120)" || { echo "$t FAILED"; tail -n 6 $L/smoke_$t.log | cut -c1-200; }; }
run query mice2 r2 g3r zq gaps=reh hide=0 fill=0 query=3 qfile=_r3 qthr=.8 epochs=.3 shape=1
run joint mice2,mice1 n1h g3h zj gaps=reh epochs=.2 shape=1 prom=a6 promote=.9
run second mice2 n1h g3h zf gaps=reh ft=12 from=zj shape=1 neg=n1hn
