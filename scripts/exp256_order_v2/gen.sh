# EXP256: one generation. usage: gen.sh chain_in hide net_tag s5_mouse1,s5_mouse2 decode_name chain_out [mice]
# networks on the chain -> decode both mice (also re-estimates passes) -> links from all ten recordings -> one sequence per pass
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2
C=$1; H=$2; T=$3; S=$4; D=$5; O=$6; M=${7:-"mice2 mice1"}
for m in $M; do
  s5=${S%%,*}; if [ $m = mice2 ]; then s5=${S##*,}; fi
  n=$(ls $L/bnet_${T}f*s*_$m.pt 2>/dev/null | wc -l)
  if [ "$n" -lt 16 ]; then $P -u -B bnet2.py $m $T chain=$C hide=$H fold=0,1,2,3,4,5,6,7 n=2 s5=$s5 > $L/bnet2_${T}_$m.log 2>&1 || exit 2; fi
  if [ ! -f $L/passes_${D}_$m.npz ]; then $P -u -B ctxdec7.py $C $H $D $m net=$T s5=$s5 rounds=2 > $L/ctx_${D}_$m.log 2>&1 || exit 3; fi
  grep "HIDDEN\|certainty" $L/ctx_${D}_$m.log | tail -n 3
done
if [ "$O" != "-" ]; then
  $P -u -B links7.py $T $D $D $C ${O}x $S 1 4 > $L/links7_$O.log 2>&1 || exit 4
  $P -u -B oneway.py linkev_${T}_${D}_${D}.npy ${O}x $O | tee -a $L/links7_$O.log
fi
date
