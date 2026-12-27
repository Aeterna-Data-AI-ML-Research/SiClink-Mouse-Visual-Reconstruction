#!/bin/bash
# EXP260: take over a machine that adopt.sh or this script guards, with a later end (start this first, then stop the old guard with kill -9, so that its ending does not run). Same ending: copy back, wipe, remove, in every case.      usage: extend.sh out_dir end_epoch_seconds
OUT=$1; END=$2; A=$(cat "$OUT/address") || exit 1; SSHC=${A% *}; HOST=${A##* }
ID=$(python3 -I -c "import json,sys;print(json.load(open(sys.argv[1]))['id'])" "$OUT/create.json"); [ -n "$ID" ] || exit 1
finish() {
  trap - EXIT INT TERM
  rsync -az -e "$SSHC" $HOST:/workspace/siclink/out/ "$OUT/" && echo "results copied back"
  $SSHC $HOST 'rm -rf /workspace/siclink /tmp/siclink260' && echo "data wiped on the machine"
  for i in 1 2 3 4 5; do runpodctl pod remove $ID && break; sleep 10; done
  rm -f "$OUT/address"; echo "running machines left on the account:"; runpodctl pod list
}
# new timer inside the machine first (20 minutes after the end), then the old one is stopped
S=$(( END - $(date +%s) + 1200 )); [ $S -gt 0 ] || exit 1
N=/root/timer_$END.sh
$SSHC $HOST "sed 's/^sleep [0-9]*;/sleep $S;/' /root/timer.sh > $N; grep -c 'sleep $S;' $N" | grep -qx 1 || exit 1
$SSHC $HOST "setsid bash $N > /dev/null 2>&1 < /dev/null & sleep 1; for p in \$(pgrep -f '^bash /root/timer'); do grep -qz timer_$END /proc/\$p/cmdline || kill \$p; done; pgrep -af '^bash /root/timer'" || exit 1
trap finish EXIT; trap 'exit 1' INT TERM
echo "machine $ID kept until $(date -r $END +%H:%M)"
touch "$OUT/adopted"
while [ ! -f "$OUT/stop" ] && [ $(date +%s) -lt $END ]; do sleep 5; done
