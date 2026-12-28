#!/bin/bash
# EXP265 while the external drive is away: resend the corrected test, run job139.sh (both mice), save the results to /tmp/siclink262/save30
P=/private/tmp/siclink262/pod30.sh; cd /private/tmp/siclink262 || exit 1
/Users/mz/.venvs/siclink/bin/python -I -c "import ast; ast.parse(open('up_dn/broadgpu_dn.py').read())" || exit 1
bash $P put up_dn/broadgpu_dn.py || exit 1
bash $P run "cd /workspace/siclink/scripts/exp260_task4; rm -f /workspace/siclink/out/dense_mice?.log; setsid bash job139.sh > /workspace/siclink/out/job139.log 2>&1 < /dev/null & sleep 1; echo started job139"
sleep 90
for i in $(seq 1 200); do
  bash $P run "grep -q 'finished' /workspace/siclink/out/job139.log" 2>/dev/null && break
  sleep 30
done
bash $P save; date "+%H:%M"; cat /tmp/siclink262/save30/job139.log | cut -c1-900; echo chain-done
