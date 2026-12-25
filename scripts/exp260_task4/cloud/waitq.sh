# usage: waitq.sh out_dir      ends when the queue of jobq.sh is empty and nothing of it runs (exit 3: machine lost); prints the results
A=$(cat $1/address); f=0
while true; do
  sleep 60
  r=$($A 'a=$(wc -l < /tmp/q.txt); b=$(ps -eo args | grep -c "^python.*[md][be][rc]2*\.py"); echo $((a + b))' 2> /dev/null) || r=x
  if [ "$r" = x ] || [ -z "$r" ]; then f=$((f + 1)); [ $f -ge 5 ] && { echo "machine does not answer"; exit 3; }
  elif [ "$r" = 0 ]; then $A 'cat /workspace/siclink/out/queue.log' | tee $1/queue.log; exit 0
  else f=0; fi
done
