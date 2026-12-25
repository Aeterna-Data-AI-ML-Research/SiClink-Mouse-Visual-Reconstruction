# EXP252 GPU queue, one job at a time. Usage: chain3.sh PID_TO_WAIT_FOR
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6 || exit 1
P="/Users/mz/.venvs/siclink/bin/python -B"; S=scripts/exp252_neuroclip_t3; R=runs/exp252_neuroclip_t3
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 5; done; fi
say() { echo "$(date +%H:%M:%S) $*"; }
nc() { # mouse seed transform tag [extra nc.py flags]
  m=$1; s=$2; t=$3; g=$4; shift 4
  [ -f $R/ll_${m}_${t}_sd$s$g.npy ] && return
  say "train $m $t seed $s $g $*"
  $P $S/nc.py train --mouse $m --seed $s --transform $t --shifts $R/shifts.json --tag "$g" $* > $R/train_${m}_${t}_sd$s$g.log 2>&1 || say "FAILED $m $t $s $g"
}
nc mice2 1 anscombe _t1 --t1
say "micro-gaze seed 1"; $P $S/mg.py --seeds 1_t1 > $R/mg_1_t1.log 2>&1 || say "FAILED mg"
say "test trials"; $P $S/deploy.py nc --name anscombe:0: --name anscombe:1:_t1 > $R/deploy_nc.log 2>&1 || say "FAILED deploy nc"
$P $S/deploy.py cross --seeds 0 > $R/deploy_cross.log 2>&1 || say "FAILED deploy cross"
say "first part finished"
