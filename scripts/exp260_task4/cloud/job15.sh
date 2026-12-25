# EXP260: how much weight should unusual shapes get? Same check characters and the same simulated shapes under several practice sets (weights per image: known, font, recombined, strokes, variants, halves, thirds, strokes 2)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
while pgrep -f '[b]ash job16.sh' > /dev/null; do sleep 2; done
while read m k t; do [ $m = mice1 ] && tt=1.5,3 || tt=1,2; echo "$m _AX poolx $k best temp=$tt steps=60 n=16 sim=150 simk=2,5,6 out=$t"; done <<'R' | xargs -P 2 -I{} bash -c 'set -- {}; python mbr.py "$@" 2>&1 | grep "OCF\|Error" | cut -c1-260'
mice2 1,1,1,.5,0,0,0,0,0,0 p0
mice2 1,1,1,.5,.05,.1,.1,.1,0,0 p1
mice2 1,1,.2,.1,0,0,0,0,0,0 p2
mice2 1,1,1,.5,.5,.7,.5,.3,0,0 p3
mice1 1,1,1,.5,0,0,0,0,0,0 p0
mice1 1,1,1,.5,.05,.1,.1,.1,0,0 p1
mice1 1,1,.2,.1,0,0,0,0,0,0 p2
mice1 1,1,1,.5,.5,.7,.5,.3,0,0 p3
R
echo finished
