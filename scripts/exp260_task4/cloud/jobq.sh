# EXP260: a queue for the rented card. Lines of /tmp/q.txt are run by two workers ("mb ..." = mbr.py, "dr mouse tag ..." = dec2.py), short of memory: tried again. Results: out/queue.log.  Add lines with add.sh
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out; X=/tmp/siclink260; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True L X
touch /tmp/q.txt
run() { set -- $1; c=$1; shift; o=/tmp/q_$BASHPID.txt
  if [ $c = mb ]; then python mbr.py "$@" > $o 2>&1; grep "OCF" $o | grep -v "start: " | cut -c1-260 >> $L/queue.log
  else m=$1; t=$2; shift 2; python -u dec2.py $m 6 tag=_$t "$@" > $L/dec2_${m}_$t.log 2>&1; cp $L/dec2_${m}_$t.log $o; cp $X/d_${m}_6_$t.* $L/ 2> /dev/null; grep "kept out" $o >> $L/queue.log; fi
  if grep -q OutOfMemory $o; then sleep 20; (flock 9; echo "$c $c0" >> /tmp/q.txt) 9> /tmp/q.lock; elif grep -q Error $o; then echo "FAILED $c $c0: $(grep Error $o | tail -n 1 | cut -c1-200)" >> $L/queue.log; fi; }
work() { while true; do l=$( (flock 9; head -n 1 /tmp/q.txt; sed -i 1d /tmp/q.txt) 9> /tmp/q.lock); [ -z "$l" ] && { sleep 2; continue; }; c0="${l#* }"; run "$l"; done; }
work & work & wait
