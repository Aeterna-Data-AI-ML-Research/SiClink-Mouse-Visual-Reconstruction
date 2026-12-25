# EXP252 GPU queue, last part: test scores of CrossMouse seed 1, then NeuroCLIP on all four repeats. Usage: chain6.sh PID_TO_WAIT_FOR
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6 || exit 1
P="/Users/mz/.venvs/siclink/bin/python -u -B"; S=scripts/exp252_neuroclip_t3; R=runs/exp252_neuroclip_t3
if [ -n "$1" ]; then while kill -0 "$1" 2>/dev/null; do sleep 5; done; fi
say() { echo "$(date +%H:%M:%S) $*"; }
say "CrossMouse seed 1 test scores"; $P $S/deploy.py cross --seeds 1 --tag _t1 > $R/deploy_cross1.log 2>&1 || say "FAILED cross test"
for m in mice1 mice2; do
  say "train $m anscombe seed 2 _t1 on all repeats"; $P $S/nc.py train --mouse $m --seed 2 --transform anscombe --shifts $R/shifts.json --tag _t1 --t1 --full > $R/train_${m}_anscombe_full_sd2_t1.log 2>&1 || say "FAILED $m full"
done
say "third part finished"
