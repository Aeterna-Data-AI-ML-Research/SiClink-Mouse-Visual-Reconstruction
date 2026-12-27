# EXP262: settings of the drawing step with the full alignment, on every 4th check character only. usage: tune.sh mouse temperatures
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4
P=/Users/mz/.venvs/siclink/bin/python
run() {
  o=$1; shift
  $P -B mbr.py $M _AB pool 1,1,1,.5,0,0,0,0,0,0 w0 oof=oofu only=4 full=1 out=_t62$o "$@" > /tmp/tune_${M}_$o.log 2>&1
  grep "temperature.*official" /tmp/tune_${M}_$o.log | sed "s/^.*| check characters/$M $o/" | cut -c1-240 >> /tmp/tune_$M.txt
}
M=$1; T=$2; C=$3
: > /tmp/tune_$M.txt
run a steps=60 lr=.4 temp=$C
run b steps=120 lr=.4 temp=$C fresh=10
run c steps=60 lr=.4 temp=$T fresh=10
echo finished >> /tmp/tune_$M.txt
