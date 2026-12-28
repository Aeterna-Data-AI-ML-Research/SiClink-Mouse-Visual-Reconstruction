# usage: waitbd.sh out_dir      waits for the tests of the outside suggestions (gabor.py, both.py, dec2.py g0 and g1) and prints their results
A=$(cat $1/address)
while true; do
  $A 'pgrep -f "[m]em.sh" > /dev/null && echo busy || echo done' > /tmp/bdstate.txt 2> /dev/null
  grep -q done /tmp/bdstate.txt && break
  sleep 15
done
$A 'L=/workspace/siclink/out; grep "CHECK\|Error" $L/gabor.log | cut -c1-600; cat $L/both_mice?.log | grep "weight of\|Error" | cut -c1-330; tail -qn 1 $L/dec2_mice2_g?.log | cut -c1-250; grep "receptive" $L/dec2_mice2_g1.log; grep "out=t[125]\|out=k5" $L/queue.log | sed "s/_U poolo//; s/start.*chosen//" | cut -c1-230; date'
