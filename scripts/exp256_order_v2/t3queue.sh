# EXP261, on the rented machine: works through the lines of /tmp/t3q (mouse tag args...), as many at a time as $1 says. New lines can be added at any moment; the file stop ends it.
cd /workspace/siclink/data/wt/scripts/exp256_order_v2; touch /tmp/t3q
worker() { while [ ! -f /tmp/t3stop ]; do
  l=$(flock /tmp/t3lock -c 'head -n 1 /tmp/t3q; sed -i 1d /tmp/t3q'); [ -z "$l" ] && { sleep 3; continue; }
  while :; do f=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits); [ "$f" -gt 5500 ] && break; sleep 4; done
  bash job.sh $l; done; }
for i in $(seq 1 $1); do sleep $((4 * i)); worker & done; wait
