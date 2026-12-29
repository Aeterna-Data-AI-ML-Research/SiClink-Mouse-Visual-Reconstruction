# EXP271, Dec 29: the cost test of the pair pools on the measured check characters (pairtest.py mode=check), both mice side by side on one rented card. The Mac needs about a quarter of an hour per arm today.
# Pools: ck = pair lists of the check characters (200 each); cx = ck + the likeliest pairs under the learned shares (poolpt). 150 check characters, arms: weights in use, pool at 15% / 30% of the prior.
# No Task 4 test recordings on the machine: mode=check uses only measured session 6 TRAINING characters (b_<mouse>.npz: held, one) and the part shares (partem_real_*.npz, 9,511 numbers per mouse).
L=/workspace/siclink/out; export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8; cd /workspace/siclink || exit 1
python -m pip install -q --break-system-packages scipy pillow > /dev/null 2>&1
python -u scripts/exp271_parts/priortop.py join=1 base=poolck:ck out=cx 2>&1 | tail -n 2
one() {  # mouse
  PYTHONPATH=scripts/exp260_task4 python -u scripts/exp271_parts/pairtest.py $1 mode=check pool=poolck:ck prior=stock arms=x4,sp30 nc=150 tag=_ck > $L/check_$1_ck.log 2>&1; cp /tmp/siclink262/pairtest_check_$1_21_ck.npz $L/
  PYTHONPATH=scripts/exp260_task4 python -u scripts/exp271_parts/pairtest.py $1 mode=check pool=poolcx:cx prior=stock arms=sp30,sp15 nc=150 tag=_cx > $L/check_$1_cx.log 2>&1; cp /tmp/siclink262/pairtest_check_$1_21_cx.npz $L/
  echo "$1 done $(date +%H:%M)"
}
one mice2 & one mice1 & wait
grep -h "^arm\|AGAINST\|Error" $L/check_mice*_c*.log | cut -c1-330
rm -rf /tmp/siclink262; echo finished
