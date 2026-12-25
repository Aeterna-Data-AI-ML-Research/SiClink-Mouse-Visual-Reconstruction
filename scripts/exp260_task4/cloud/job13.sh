# EXP260: settings of the expected-score drawings (mbr.py): start, temperature, samples and steps, directions; simulated shapes of three kinds
cd /workspace/siclink/scripts/exp260_task4 || exit 1; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
while pgrep -f '[b]ash job10.sh' > /dev/null; do sleep 2; done
K=1,1,1,.5,0,0,0,0,0,0
while read a; do echo "$a"; done <<R | xargs -P 2 -I{} bash -c 'set -- {}; python mbr.py "$@" 2>&1 | grep "OCF\|Error" | grep -v "start: "'
mice2 _AO poolo $K z0 temp=.7,1,1.5 steps=60 n=16 out=a
mice2 _AO poolo $K best temp=1 steps=60 n=16 sim=100 out=b
mice2 _AO poolo $K z0 temp=1 steps=150 n=16 out=c
mice2 _AO poolo $K z0 temp=1 steps=60 n=16 M=500 out=d
mice2 _AO poolo $K z0 temp=1 steps=60 n=16 shr=.2 out=e
mice2 _AO poolo $K z0 temp=1 steps=60 n=16 M=150 out=f
R
echo finished
