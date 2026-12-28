# EXP264: all networks of the Task 3 mixture score the unknown trials again, no training: newer passes (t2 / t3) and unknown neighbours filled in from the newest decode (rehearsal b23w / b32w, real f4x / f5w). One after the other on the Mac's graphics chip, 1 to 4 minutes each.
# usage: refill2.sh reh | real  1 | 2          writes argap_{tag}W_{mouse}.npz. Finished ones are skipped
cd "$(dirname "$0")" || exit 1; P=${PY:-python}; L=../../runs/exp256_order_v2; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}; how=$1; m=mice$2; R=""; s5=""
[ $2 = 1 ] && { b=b32w; f=f5w; four="cf0 crf c0 cr0"; g=""; } || { b=b23w; f=f4x; four="cf0 crf cf2 crf2"; g="gf0 grf"; }
if [ $how = real ]; then R=R; b=$f; [ $2 = 2 ] && s5="s5=_q" || s5="s5="; a="t3 g3r"; o="gaps=q3 hide=0 $s5 prom=$b"; else a="t2 g3h"; o="gaps=p2 prom=$b"; fi
say() { if [ $how = real ]; then echo "[$(date +%H:%M)] $m $1 ready"; else echo "[$(date +%H:%M)] $($P -B argapfuse.py $m p2 $1 2>&1 | grep "^$m" | cut -c1-200)"; fi; }
one() { t=$1; f=$2; shift 2; [ -f $L/argap_${t}W_$m.npz ] || nice -n 2 $P -u -B $f $m ${a% *} ${a#* } ${t}W $o fill=.25 img=1 load=1 from=$t "$@" > $L/refill_${t}W_$m.log 2>&1 || { echo "$m $t FAILED $(tail -n 1 $L/refill_${t}W_$m.log | cut -c1-200)"; return 1; }; say ${t}W; }
for t in $four; do case $t in *2) x="h=512 p=.35";; *) x="";; esac; case $t in cr*) x="$x rev=1";; esac; one $R$t arnet4b.py $x || exit 2; done
for t in $g; do [ $t = grf ] && x=rev=1 || x=""; one $R$t arnet5.py bins=50 cross=1 $x || exit 2; done
for t in k8f k9f; do [ $t = k9f ] && x=rev=1 || x=""; one $R$t arnet6.py cross=1 bins=50 rec=1 seq=16 own=1 $x || exit 2; done
echo "finished $how $m"
