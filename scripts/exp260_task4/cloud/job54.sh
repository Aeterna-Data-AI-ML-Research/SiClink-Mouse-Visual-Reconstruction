# EXP262: why does the extra evidence hurt mouse 1 with 16 repeats? weights and temperatures there (recordings 1-4 joined); evidence learned from 4 repeats (k4) or 16 (k16)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
for m in mice1 mice2; do python -u belief13.py $m parts=1 rec=7 rep=16 ev=k4s16,k16s16 reg=0,.1 ws=0,.3,.7 rs=.8,1.2,1.6,2,3 all=1 > $L/belief13_all_$m.log 2>&1; grep -h "ALL\|Error" $L/belief13_all_$m.log | cut -c1-200; done
one() { set -- $1; m=$1; n=$2; shift 2; python mbr.py $m _Z pool 1,1,1,.5,0,0,0,0,0,0 best rec=7 rep=16 oof=oofz bad=bad0 full=1 fresh=10 lr=.4 steps=120 n=16 out=_$n "$@" > $L/draw7_${n}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n.npz $L/r7_${n}_$m.npz; grep -h "temperature.*official\|Error" $L/draw7_${n}_$m.log | sed "s/^.*| check characters/$n $m/" | cut -c1-200; }
export -f one
xargs -P 2 -I{} bash -c 'one "{}"' <<'R'
mice1 wa reg=curved:.1 regrep=4 net=k4s16:.7 temp=3
mice1 wb reg=curved:.05 regrep=4 net=k4s16:.3 temp=3.5
mice1 wc temp=4.5
mice2 wc temp=3.2
mice1 wd reg=curved:.1 regrep=16 net=k16s16:.7 temp=4
mice2 wa reg=curved:.1 regrep=4 net=k4s16:.7 temp=2.2
mice2 wd reg=curved:.1 regrep=16 net=k16s16:.7 temp=3
R
echo finished
