# EXP262: the weights of the practice images act without the temperature (mbr.py prior=1). Until now weight^(1/temperature): 640,000 images of weight .02 count as .3 each at temperature 3.5, ten times too much; small families with weight 9 count as 1.9, five times too little.
# all24 and big sets, the same shapes and noise as job57 / job58
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python -c 'import scipy, PIL' 2> /dev/null || python -m pip install -q --break-system-packages scipy pillow 2>&1 | tail -n 1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
[ -f $X/bigpool.npz ] || python ../exp262_new/bigpool.py 400000 240000 cores=13 || exit 1
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
[ -f $X/e_mice1_6_big.npz ] || python -u predict.py bigpool _big u1,u2,u3,u4 0 whole 2>&1 | tail -n 3
python ../exp262_new/widepool2.py pool _famb _fam,_fam2,_fam3 _V > $L/all_weights.txt 2> $L/all_names.txt || { tail -n 3 $L/all_names.txt; exit 1; }
python ../exp262_new/widepool3.py $(cat $L/all_weights.txt) _V _big _B > $L/big_weights.txt || exit 1
export A=$(cat $L/all_weights.txt) B=$(cat $L/big_weights.txt)
one() { set -- $1; m=$1; n=$2; s=$3; t=$4; r=$5; shift 5; W=$A; p=poolv; e=_V; [ $s = big ] && { W=$B; p=poolb; e=_B; }; python mbr.py $m $e $p $W best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t rep=$r out=_$n "$@" > $L/draw13_${n}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n.npz $L/v_${n}_$m.npz; echo "$n $m done"; grep -h Error $L/draw13_${n}_$m.log; }
export -f one
Q="sim=80 simk=1,2,3,12,13,30,31,32,33 only=20 prior=1"
printf '%s\n' "mice1 pall20 all 3.5 20 $Q" "mice2 pall20 all 2 20 $Q" "mice1 pbig20 big 3.5 20 $Q" "mice2 pbig20 big 2 20 $Q" "mice1 pall5 all 2.5 5 prior=1" "mice2 pall5 all 1.5 5 prior=1" "mice1 pbig5 big 2.5 5 prior=1" "mice2 pbig5 big 1.5 5 prior=1" "mice1 big5 big 2.5 5" "mice2 big5 big 1.5 5" | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
