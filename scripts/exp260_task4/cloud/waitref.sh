# usage: waitref.sh out_dir      waits until both refine.py runs are finished (or have failed) and prints their results
A=$(cat $1/address)
while true; do
  $A 'pgrep -f "[r]efine.py" > /dev/null && echo busy || echo done' > /tmp/refstate.txt 2> /dev/null
  grep -q done /tmp/refstate.txt && break
  sleep 20
done
$A 'for m in mice1 mice2; do grep "round 3\|drawing:\|Error" /workspace/siclink/out/refine_$m.log | cut -c1-420; done; tail -n 8 /workspace/siclink/out/queue.log | cut -c1-300'
