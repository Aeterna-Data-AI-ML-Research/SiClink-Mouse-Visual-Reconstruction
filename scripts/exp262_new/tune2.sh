# EXP262: temperatures (every 4th character), then the final check on the other 257: as submitted (shifts only) against the full alignment. usage: tune2.sh mouse temperatures chosen_temperature
cd /tmp/siclink262/scripts/exp260_task4
P=/Users/mz/.venvs/siclink/bin/python
run() {
  o=$1; shift
  $P -B mbr.py $M _AB pool 1,1,1,.5,0,0,0,0,0,0 w0 oof=oofu out=_t62$o "$@" > /tmp/tune_${M}_$o.log 2>&1
  grep "temperature.*official" /tmp/tune_${M}_$o.log | sed "s/^.*| check characters/$M $o/" | cut -c1-240 >> /tmp/tune_$M.txt
}
M=$1; T=$2; C=$3
run c only=4 full=1 steps=60 lr=.4 temp=$T
echo "finished c" >> /tmp/tune_$M.txt
run r0 only=-4 full=0 steps=120 n=16 lr=.4 temp=$C
run r1 only=-4 full=1 steps=120 lr=.4 fresh=10 temp=$C
echo "finished r" >> /tmp/tune_$M.txt
