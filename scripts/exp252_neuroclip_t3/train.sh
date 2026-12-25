#!/bin/bash
# Usage: train.sh SEED [extra nc.py arguments]. Trains both mice one after the other; finished models are skipped.
cd "$(dirname "$0")/../.."; R=runs/exp252_neuroclip_t3; sd=$1; shift
for m in mice1 mice2; do
  [ -f $R/ll_${m}_anscombe_sd$sd.npy ] || caffeinate -i /Users/mz/.venvs/siclink/bin/python -B scripts/exp252_neuroclip_t3/nc.py train --mouse $m --seed $sd --shifts $R/shifts.json "$@" > $R/train_${m}_sd$sd.log 2>&1
done
tail -n 4 $R/train_*_sd$sd.log
