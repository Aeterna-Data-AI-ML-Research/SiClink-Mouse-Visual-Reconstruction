# EXP259: score the unknown trials again with networks that exist, no training: new passes, new gap lists, neighbours filled in from a better decode (belief of 1/4 or more).
# usage: refill.sh mouse passes gaps belief suffix "tag tag ..." [real]      writes argap_{tag}{suffix}_{mouse}.npz
# Tags with r after the first letter or at the start (cr0, crf, r0, rf) read backward; c-tags use the image input (arnet4b.py), the others are the networks of EXP258 (arnet_b.py). *2 = 512 wide.
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2 || exit 1
P=/Users/mz/.venvs/siclink/bin/python; L=../../runs/exp256_order_v2; m=$1; ps=$2; gp=$3; d=$4; s=$5; how=${7:-reh}
if [ $how = real ]; then a="gaps=$gp hide=0"; c=g3r; [ $m = mice2 ] && a="$a s5=_q" || a="$a s5="; else a="gaps=$gp"; c=g3h; fi
for t in $6; do
  b=${t#R}; o=""; f=arnet_b.py
  case $b in c*) f=arnet4b.py; o="img=1"; case $b in *2) o="$o h=512 p=.35";; esac;; esac
  case $b in cr*|r*) o="$o rev=1";; esac
  [ -f $L/argap_$t${s}_$m.npz ] || $P -u -B $f $m $ps $c $t$s $a $o load=1 from=$t prom=$d fill=.25 > $L/refill_$t${s}_$m.log 2>&1 || { echo "$t failed"; tail -n 3 $L/refill_$t${s}_$m.log | cut -c1-200; continue; }
  if [ $how = real ]; then echo "[$(date +%H:%M)] $m $t$s ready"; else echo "[$(date +%H:%M)] $($P -B argapfuse.py $m $gp $t$s | grep "^$m" | cut -c1-200)"; fi
done
