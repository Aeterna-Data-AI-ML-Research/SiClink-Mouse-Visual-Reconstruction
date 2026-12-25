#!/bin/bash
# wait until a job ends on the machine; copies the results to this computer every 2 minutes. Exit code 3: the machine is gone (start keep.sh and on.sh again, finished parts are skipped).      usage: wait.sh out_dir job
A=$(cat "$1/address") || exit 3; S=${A% *}; R=${A##* }; n=0; lost=0
while true; do
  $S $R "pgrep -f '[b]ash $2.sh' > /dev/null" 2> /dev/null; c=$?
  if [ $c = 1 ]; then break; elif [ $c = 0 ]; then lost=0; else lost=$((lost + 1)); fi
  if [ $lost -ge 6 ] || [ ! -f "$1/address" ]; then echo "MACHINE LOST"; runpodctl pod list; tail -n 30 "$1/$2.log"; exit 3; fi
  n=$((n + 1)); [ $((n % 12)) = 0 ] && rsync -az -e "$S" $R:/workspace/siclink/out/ "$1/" 2> /dev/null
  sleep 10
done
rsync -az -e "$S" $R:/workspace/siclink/out/ "$1/"; tail -n 30 "$1/$2.log"
