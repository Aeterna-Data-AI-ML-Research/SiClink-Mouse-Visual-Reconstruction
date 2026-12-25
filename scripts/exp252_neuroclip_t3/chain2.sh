# EXP252 GPU queue, one job at a time. Usage: chain2.sh PID_TO_WAIT_FOR
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6 || exit 1
P="/Users/mz/.venvs/siclink/bin/python -B"; S=scripts/exp252_neuroclip_t3; R=runs/exp252_neuroclip_t3
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 5; done; fi
nc() { # mouse seed transform tag [extra nc.py flags]
  m=$1; s=$2; t=$3; g=$4; shift 4; f=""
  case "$*" in *--full*) f=_full;; esac
  [ -f $R/ll_${m}_${t}${f}_sd$s$g.npy ] && return
  echo "$(date +%H:%M:%S) start $m $t seed $s $g $*"
  $P $S/nc.py train --mouse $m --seed $s --transform $t --shifts $R/shifts.json --tag "$g" $* > $R/train_${m}_${t}${f}_sd$s$g.log 2>&1 || echo "FAILED $m $t $s $g $*"
}
for m in mice1 mice2; do nc $m 1 anscombe _t1 --t1; done
for m in mice1 mice2; do nc $m 1 anscombe _t1 --t1 --full; done
for m in mice1 mice2; do nc $m 0 anscombe "" --full; done
echo "$(date +%H:%M:%S) queue finished"
