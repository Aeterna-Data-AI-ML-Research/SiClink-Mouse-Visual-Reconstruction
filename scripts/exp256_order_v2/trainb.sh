# EXP256: ensembles of boundary networks. v1..v4 never saw that session (Task 3, rehearsals, calibration); v5 trained on all four (Task 2 session)
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python
CH=$1; T=$2; shift 2
for m in "$@"; do
  for s in 0 1 2; do
    for v in 4 3 2 1 none; do
      n=$v; if [ $v = none ]; then n=5; fi
      $P -u -B bnet.py $m ${T}v${n}s$s chain=$CH val=$v seed=$s steps=360 p=.6 q=16 d=96 wd=1 lr=1e-3 low=.1 | grep "off\|on\]\|late net on\|step 360" | cut -c1-140
    done
  done
done
