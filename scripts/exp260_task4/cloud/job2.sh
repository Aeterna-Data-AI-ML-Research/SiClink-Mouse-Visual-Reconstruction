# EXP260: (1) three more seeds of the two best settings (arguments A and B), (2) averages, (3) drawing networks for both mice, two at a time. Test recordings are not on this machine; the shapes of Task 4 are drawn later with load=1.
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; X=/tmp/siclink260; export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 L X
. ./job2.conf
one() { t=$1; shift; [ -f $X/core_$t.pt ] || python -u core.py tag=$t "$@" > $L/core_$t.log 2>&1; cp $X/core_$t.pt $L/
  for m in mice1 mice2; do grep -q half $L/rg_${m}_$t.log 2> /dev/null || flock /tmp/rg.lock python rg.py $m $t $t _${t}m > $L/rg_${m}_$t.log 2>&1; done
  echo "$t :: $(cat $L/rg_mice?_$t.log | grep half | tr '\n' ' ')"; }
export -f one
for s in 1 2 3; do echo "a$s seed=$s $A"; echo "b$s seed=$s $B"; done | xargs -P 4 -I{} bash -c 'one {}'
for m in mice1 mice2; do python ens.py $m _A $TA,_a1m,_a2m,_a3m; python ens.py $m _B $TB,_b1m,_b2m,_b3m; python ens.py $m _AB $TA,_a1m,_a2m,_a3m,$TB,_b1m,_b2m,_b3m; cp $X/e_${m}_6_AB.npz $L/; done
dr() { set -- $1; python -u dec2.py $1 6 enc=$2 steps=$3 seed=$4 tag=_$5 pool=5 > $L/dec2_$1_$5.log 2>&1; cp $X/d_$1_6_$5.* $L/; grep "OCF.*+-\|Error" $L/dec2_$1_$5.log; }
export -f dr
printf '%s\n' "mice1 _AB 4000 0 k0" "mice2 _AB 4000 0 k0" "mice1 _AB 4000 1 k1" "mice2 _AB 4000 1 k1" | xargs -P 2 -I{} bash -c 'dr "{}"'
