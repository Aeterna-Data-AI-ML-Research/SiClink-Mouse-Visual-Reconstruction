# EXP261, on the rented machine: one network of arnet6.py.     usage: job6.sh reh|real mouse tag args...      from=TAG waits for that first stage
cd /workspace/siclink/data/wt/scripts/exp256_order_v2; how=$1; m=$2; t=$3; shift 3; L=/workspace/siclink/out/t3; R=../../runs/exp256_order_v2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
f=$(echo " $*" | sed -n "s/.* from=\([^ ]*\).*/\1/p"); while [ -n "$f" ] && [ ! -f $R/arnet6_${f}_$m.pt ]; do sleep 3; done
if [ $how = real ]; then a="q3 g3r $t gaps=q3 hide=0"; [ $m = mice2 ] && a="$a prom=f3 s5=_q" || a="$a prom=f1 s5="; else a="p2 g3h $t gaps=p2 prom=b13"; fi
for try in 1 2 3; do
  while :; do exec 8> /tmp/t3mem; flock 8; [ $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -gt 9000 ] && break; flock -u 8; sleep 3; done
  python -u arnet6.py $m $a fill=.25 img=1 cross=1 "$@" > $L/${t}_$m.log 2>&1 8>&- & p=$!; sleep 40; flock -u 8
  wait $p && break; grep -q OutOfMemory $L/${t}_$m.log || { echo "$m $t FAILED $(tail -n 1 $L/${t}_$m.log | cut -c1-200)" >> $L/results.txt; exit 1; }; sleep 15
done
s=$(grep step $L/${t}_$m.log | tail -n 1 | sed 's/.*unseen/unseen/' | cut -c1-110)
if [ $how = real ]; then echo "REAL $m $t $* | $s" >> $L/results.txt; cp $R/argap_${t}_$m.npz $L/; else echo "$m $t $* | $s | $(python argapfuse.py $m p2 $t | grep "^$m" | cut -c1-230)" >> $L/results.txt; cp $R/argap_${t}_$m.npz $L/; fi
cp $R/arnet6_${t}_$m.pt $L/ 2>/dev/null
