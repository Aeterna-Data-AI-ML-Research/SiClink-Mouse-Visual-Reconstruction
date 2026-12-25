# EXP252 GPU queue, second part. Usage: chain4.sh PID_TO_WAIT_FOR
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6 || exit 1
P="/Users/mz/.venvs/siclink/bin/python -B"; S=scripts/exp252_neuroclip_t3; R=runs/exp252_neuroclip_t3
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 5; done; fi
say() { echo "$(date +%H:%M:%S) $*"; }
say "CrossMouse seed 1 with Task 1 trials"; $P $S/cross.py train --seed 1 --epochs 45 --tag _t1 --t1 > $R/cross_sd1_t1.log 2>&1 || say "FAILED cross"
for m in mice1 mice2; do
  say "train $m pow75 seed 2 _t1"; $P $S/nc.py train --mouse $m --seed 2 --transform pow75 --shifts $R/shifts.json --tag _t1 --t1 > $R/train_${m}_pow75_sd2_t1.log 2>&1 || say "FAILED $m pow75"
done
say "second part finished"
