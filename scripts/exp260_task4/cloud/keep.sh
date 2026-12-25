#!/bin/bash
# EXP260: one rented GPU for a working session. Creates it, uploads code and inputs, then waits until the file OUT/stop appears or the hours are over; then copies the results back, wipes the data and removes the machine.
# The removal happens in every case (trap); a timer inside the machine does the same 20 minutes later if this computer is offline. Jobs are started with on.sh, results fetched with get.sh.
# usage: keep.sh hours in_dir out_dir ["GPU name"]
H=/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts; HOURS=$1; IN=$2; OUT=$3; GPU=${4:-NVIDIA GeForce RTX 4090}
KEY=$HOME/.runpod/ssh/runpodctl-ssh-key; mkdir -p "$OUT"; rm -f "$OUT/stop" "$OUT/address"; ID=""; IP=""; T0=$(date +%s)
finish() {
  trap - EXIT INT TERM
  if [ -n "$ID" ]; then
    if [ -n "$IP" ]; then
      rsync -az -e "$SSHC" root@$IP:/workspace/siclink/out/ "$OUT/" && echo "results copied back"
      $SSHC root@$IP 'rm -rf /workspace/siclink /tmp/siclink260' && echo "data wiped on the machine"
    fi
    for i in 1 2 3 4 5; do runpodctl pod remove $ID && break; sleep 10; done
  fi
  rm -f "$OUT/address"
  echo "machine $ID existed for $(( ($(date +%s) - T0) / 60 )) minutes; running machines left on the account:"; runpodctl pod list
}
trap finish EXIT; trap 'exit 1' INT TERM
runpodctl pod create --name siclink-task4 --image runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404 --gpu-id "$GPU" --min-cuda-version 12.8 --container-disk-in-gb 80 --volume-in-gb 0 --ports 22/tcp --wait --wait-timeout 12m > "$OUT/create.json" 2> "$OUT/create.err" || { cat "$OUT/create.err"; ID=$(sed -n 's/.*"id": *"\([a-z0-9]*\)".*/\1/p' "$OUT/create.err" | head -n 1); exit 1; }
read ID IP PORT <<< "$(python3 -I -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['id'],d['ssh']['ip'],d['ssh']['port'])" "$OUT/create.json")"
echo "machine $ID ready after $(( $(date +%s) - T0 )) s"; [ -n "$PORT" ] || exit 1
SSHC="ssh -p $PORT -i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$OUT/known_hosts -o ServerAliveInterval=20 -o ConnectTimeout=20"
cat > "$OUT/timer.sh" <<X
export RUNPOD_API_KEY=\$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_API_KEY=//p')
[ "\$1" = check ] && { command -v runpodctl > /dev/null && [ -n "\$RUNPOD_API_KEY" ] && echo "self-removal possible"; exit; }
sleep $(( HOURS * 3600 + 1200 )); rm -rf /workspace/siclink /tmp/siclink260; runpodctl remove pod $ID || runpodctl pod remove $ID
X
$SSHC root@$IP "mkdir -p /workspace/siclink/scripts/exp252_neuroclip_t3 /workspace/siclink/scripts/exp260_task4 /workspace/siclink/out /tmp/siclink260; cat > /root/timer.sh; bash /root/timer.sh check; setsid bash /root/timer.sh > /dev/null 2>&1 < /dev/null & sleep 1" < "$OUT/timer.sh" || exit 1
$SSHC root@$IP "command -v rsync > /dev/null || (apt-get update -qq && apt-get install -y -qq rsync) > /dev/null 2>&1; command -v rsync" || exit 1
rsync -az -e "$SSHC" $H/exp252_neuroclip_t3/*.py root@$IP:/workspace/siclink/scripts/exp252_neuroclip_t3/ || exit 1
rsync -az -e "$SSHC" $H/exp260_task4/*.py $H/exp260_task4/cloud/job*.sh root@$IP:/workspace/siclink/scripts/exp260_task4/ || exit 1
A=$(date +%s); rsync -a -e "$SSHC" "$IN"/ root@$IP:/tmp/siclink260/ || exit 1
echo "inputs uploaded in $(( $(date +%s) - A )) s"
rsync -az --exclude "._*" --exclude create.json --exclude create.err --exclude known_hosts --exclude timer.sh -e "$SSHC" "$OUT"/ root@$IP:/workspace/siclink/out/      # results of an earlier machine, so that finished parts are skipped
echo "$SSHC root@$IP" > "$OUT/address"
while [ ! -f "$OUT/stop" ] && [ $(( $(date +%s) - T0 )) -lt $(( HOURS * 3600 )) ]; do sleep 5; done
