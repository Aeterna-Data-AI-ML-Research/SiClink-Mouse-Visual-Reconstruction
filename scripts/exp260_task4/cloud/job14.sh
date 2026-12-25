# EXP260: the chosen vision setting (weight of session 6: 5): four copies without the check characters (u), the seven other parts for honest errors (r), then the final models on all characters (f)
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; X=/tmp/siclink260; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 L X
while pgrep -f '[b]ash job11.sh' > /dev/null; do sleep 2; done
S="epochs=48 clean=1 drop=.2 wd6=1 wd=.3 w6=5"
fit() { t=$1; shift; [ -f $L/core_$t.pt ] || { python -u core.py tag=$t "$@" > $L/core_$t.log 2>&1; cp $X/core_$t.pt $L/; }; echo "$t $(grep averaged $L/core_$t.log | cut -c1-110) $(grep Error $L/core_$t.log)"; }
export -f fit
flock /tmp/rg.lock python clean2.py -1 | cut -c1-150
{ for i in 1 2 3 4; do echo "u$i seed=$i quick=1 $S"; done; for i in 1 2 3 4 5 6 7; do echo "r$i part=$i $S"; done; for i in 1 2 3 4; do echo "f$i seed=$i hold=0 quick=1 $S"; done; } | xargs -P 3 -I{} bash -c 'fit {}'
flock /tmp/rg.lock python predict.py poolo _U u1,u2,u3,u4 | grep share
flock /tmp/rg.lock python predict.py pool _r0 u1 | grep share
for i in 1 2 3 4 5 6 7; do flock /tmp/rg.lock python predict.py pool _r$i r$i $i | grep share; done
python oof.py prefix=r out=oofu; python oof.py prefix=r out=ooff zero=1
flock /tmp/rg.lock python predict.py poolo _F f1,f2,f3,f4 -1 | grep share
cp $X/oofu_* $X/ooff_* $X/e_mice?_6_F.npz $L/
echo finished
