#!/bin/bash
# EXP265 while the external drive is away: waits for the predictions of job138.sh on the rented machine, then runs the test for both mice side by side (job139.sh), saves the results to /tmp/siclink262/save30
P=/private/tmp/siclink262/pod30.sh; cd /private/tmp/siclink262 || exit 1
K=$HOME/.runpod/ssh/runpodctl-ssh-key; S="ssh -p 14130 -i $K -o IdentitiesOnly=yes -o UserKnownHostsFile=/tmp/siclink262/save30/known_hosts -o ConnectTimeout=15"
rsync -az -e "$S" job139.sh root@209.170.80.132:/workspace/siclink/scripts/exp260_task4/ || exit 1
for i in $(seq 1 120); do
  L=$(bash $P run "grep -v WARNING /workspace/siclink/out/job138.log | cut -c1-200" 2>/dev/null)
  echo "$L" | grep -q "predictions done" && break
  echo "$L" | grep -qi "error\|No such file" && { echo "$L"; echo "STOPPED: error in job138"; exit 2; }
  sleep 30
done
echo "$L"; date "+%H:%M"
bash $P run "pkill -f '[b]ash job138.sh'; pkill -f '[b]roadgpu_dn.py'; sleep 2; cd /workspace/siclink/scripts/exp260_task4; setsid bash job139.sh > /workspace/siclink/out/job139.log 2>&1 < /dev/null & sleep 1; echo started job139"
bash $P save
for i in $(seq 1 160); do
  bash $P run "grep -q 'finished\|Traceback' /workspace/siclink/out/job139.log /workspace/siclink/out/dense_mice1.log /workspace/siclink/out/dense_mice2.log 2>/dev/null && ! pgrep -f '[b]roadgpu_dn.py' > /dev/null" 2>/dev/null && break
  sleep 30
done
bash $P save; date "+%H:%M"; cat /tmp/siclink262/save30/job139.log | cut -c1-700; echo chain-done
