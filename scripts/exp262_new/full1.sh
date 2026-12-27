# EXP262: drawings adjusted with the alignment of the official scorer (full=1) against shifts only (full=0), every 4th check character, 5 real repeats, honest errors. One mouse per call.
# usage: full1.sh mouse temperature
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4
P=/Users/mz/.venvs/siclink/bin/python
for f in 0 1; do
  $P -B mbr.py $1 _AB pool 1,1,1,.5,0,0,0,0,0,0 w0 oof=oofu only=4 full=$f temp=$2 steps=60 out=_t62f$f > /tmp/full1_$1_$f.log 2>&1
done
echo finished >> /tmp/full1_$1_1.log
