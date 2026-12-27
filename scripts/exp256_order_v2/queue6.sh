# EXP261, on the rented machine: works through /tmp/q6 (reh|real mouse tag args...), $1 networks at a time. /tmp/q6stop ends it.
cd /workspace/siclink/data/wt/scripts/exp256_order_v2; touch /tmp/q6
worker() { while [ ! -f /tmp/q6stop ]; do l=$(flock /tmp/q6lock -c 'head -n 1 /tmp/q6; sed -i 1d /tmp/q6'); [ -z "$l" ] && { sleep 3; continue; }; bash job6.sh $l; done; }
for i in $(seq 1 $1); do worker & done; wait
