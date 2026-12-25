# EXP260: settings of the expected-score drawings for mouse 1
cd /workspace/siclink/scripts/exp260_task4 || exit 1; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
while pgrep -f '[b]ash job13.sh' > /dev/null; do sleep 2; done
K=1,1,1,.5,0,0,0,0,0,0
while read a; do echo "$a"; done <<R | xargs -P 2 -I{} bash -c 'set -- {}; python mbr.py "$@" 2>&1 | grep "OCF\|Error" | grep -v "start: "'
mice1 _AO poolo $K z0 temp=2,3,5,8 steps=60 n=16 out=a
mice1 _AO poolo $K z0 temp=3 steps=150 n=16 out=b
mice1 _AO poolo $K z0 temp=1.5,3 steps=60 n=16 M=150 out=c
mice1 _AO poolo $K z0 temp=3,5 steps=60 n=16 M=500 out=d
mice1 _AO poolo $K z0 temp=2,3 steps=60 n=16 shr=.8 out=e
R
echo finished
