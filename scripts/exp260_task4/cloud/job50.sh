# EXP262: temperature and weights of the extra evidence with more repeats (recordings 1-4 joined, 16 repeats, 343 characters u1-u4 never saw; everything is learned from 4 repeats, as session 6 learns from 5)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python -c 'import scipy' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
[ -f $X/e_mice1_7_Z.npz ] || python rep16.py || exit 1
for m in mice2 mice1; do python -u clip6.py $m rec=7 tag=c2 model=0 parts=0-0 > $L/clip6_r7_$m.log 2>&1 & done; wait
grep -h "information\|c2 x 0.7\|Error" $L/clip6_r7_mice?.log | cut -c1-200
for m in mice2 mice1; do for r in 4 16; do n=c2; [ $r = 16 ] && n=c2s16; python -u belief13.py $m parts=1 rec=7 rep=$r ev=$n reg=0,.1,.2,.4 ws=0,.45,.7,1 rs=.45,.6,.8,1,1.3,1.7,2.2 > $L/belief13_r7_${m}_$r.log 2>&1; echo "$m $r repeats"; grep -h " | rank\|Error" $L/belief13_r7_${m}_$r.log | cut -c1-250 | head -n 8; done; done
one() { set -- $1; m=$1; r=$2; n=$3; shift 3; python mbr.py $m _Z pool 1,1,1,.5,0,0,0,0,0,0 best rec=7 rep=$r oof=oofz bad=bad0 full=1 fresh=10 lr=.4 steps=120 n=16 out=_$n "$@" > $L/draw7_${n}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n.npz $L/r7_${n}_$m.npz; grep -h "temperature.*official\|Error" $L/draw7_${n}_$m.log | sed "s/^.*| check characters/$n $m $r repeats/" | cut -c1-200; }
export -f one
xargs -P 2 -I{} bash -c 'one "{}"' <<'R'
mice2 16 v16 reg=curved:.1 regrep=4 net=c2s16:.7 temp=3,4.5,6.5
mice1 16 v16 reg=curved:.1 regrep=4 net=c2s16:.7 temp=5,7.5,11
mice2 4 v4 reg=curved:.1 regrep=4 net=c2:.7 temp=2,3,4.5
mice1 4 v4 reg=curved:.1 regrep=4 net=c2:.7 temp=2.5,4,6
mice2 16 n16 temp=1.5,2.2
mice1 16 n16 temp=2,3
R
echo finished
