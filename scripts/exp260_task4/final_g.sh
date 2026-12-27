cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4; P=/Users/mz/.venvs/siclink/bin/python; K=1,1,1,.5,.05,.1,.1,.1,0,0
for q in "mice2 2" "mice1 3.5"; do set -- $q
  $P -B dec2.py $1 6 tag=_f2 enc=_GX images=poolx kinds=$K oof=oofg rep=20 load=1 2>&1 | tail -n 2 | cut -c1-200
  $P -B mbr.py $1 _GX poolx $K f2 temp=$2 steps=120 n=16 lr=.4 rep=20 oof=oofg test=1 out=_g 2>&1 | tail -n 2 | cut -c1-400
done
