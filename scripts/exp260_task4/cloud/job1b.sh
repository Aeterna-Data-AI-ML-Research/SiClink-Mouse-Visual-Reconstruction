# redo the regressions that ran out of memory
cd /workspace/siclink/scripts/exp260_task4 || exit 1; L=/workspace/siclink/out
while pgrep -f '[b]ash job1.sh' > /dev/null; do sleep 2; done
for t in s1 s2 s3 s4 s5 s6 s7 s8; do for m in mice1 mice2; do grep -q half $L/rg_${m}_$t.log || flock /tmp/rg.lock python rg.py $m $t $t _${t}m > $L/rg_${m}_$t.log 2>&1; done
  echo "$t :: $(grep averaged $L/core_$t.log | cut -c1-130) :: $(cat $L/rg_mice?_$t.log | grep half | tr '\n' ' ')"; done
