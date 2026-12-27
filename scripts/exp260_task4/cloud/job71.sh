# EXP262: weights of the 280,000 further practice images (kinds 4 to 7 of poolx) without the tempering. They were .05 / .1 while tempered, which counted as about .45 / .5; with prior=1 they count as written.
# z0: left out, z1: .05 / .1 as written, z2: .45 / .5 as they used to count. Full set of the real run (poolxv and 640,000 signs), 343 real characters, 5 repeats.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; X=/tmp/siclink260; L=/workspace/siclink/out; export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True X L
python -u predict.py poolxv _XV u1,u2,u3,u4 0 whole 2>&1 | tail -n 3
python ../exp262_new/widepool3.py $(printf "1,%.0s" $(seq 33))1 _XV _big _XB base=poolxv name=poolxb > /dev/null || exit 1
for v in "z0 0 0 0 0" "z1 .05 .1 .1 .1" "z2 .45 .5 .5 .5"; do set -- $v; python ../exp262_new/xweights.py $2 $3 $4 $5 > $L/w_$1.txt; done; cut -c1-200 $L/w_z?.txt
one() { set -- $1; m=$1; n=$2; t=$3; shift 3; python mbr.py $m _XB poolxb $(cat $L/w_$n.txt) best oof=oofu full=1 fresh=10 lr=.4 steps=80 n=16 temp=$t rep=5 prior=1 out=_$n "$@" > $L/draw15_${n}_$m.log 2>&1; cp $X/d_${m}_6_bestx_$n.npz $L/v_${n}_$m.npz; echo "$n $m done"; grep -h Error $L/draw15_${n}_$m.log; }
export -f one
for n in z0 z1 z2; do echo "mice1 $n 2.5"; echo "mice2 $n 1.5"; done | xargs -P 2 -I{} bash -c 'one "{}"'
echo finished
