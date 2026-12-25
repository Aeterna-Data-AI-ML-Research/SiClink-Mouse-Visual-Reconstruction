# EXP252 GPU queue, one job at a time. Usage: chain.sh PID_TO_WAIT_FOR
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6 || exit 1
P="/Users/mz/.venvs/siclink/bin/python -B"; S=scripts/exp252_neuroclip_t3; R=runs/exp252_neuroclip_t3
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 5; done; fi
nc() { # mouse seed transform [--full]
  f=""; [ -n "$4" ] && f=_full
  [ -f $R/ll_$1_$3${f}_sd$2.npy ] && return
  echo "$(date +%H:%M:%S) start $1 $3 seed $2 $4"
  $P $S/nc.py train --mouse $1 --seed $2 --transform $3 --shifts $R/shifts.json $4 > $R/train_$1_$3${f}_sd$2.log 2>&1 || echo "FAILED $1 $3 $2 $4"
}
for m in mice1 mice2; do nc $m 0 anscombe --full; done
for m in mice1 mice2; do nc $m 1 pow75; done
for m in mice1 mice2; do nc $m 1 pow75 --full; done
echo "$(date +%H:%M:%S) queue finished"
