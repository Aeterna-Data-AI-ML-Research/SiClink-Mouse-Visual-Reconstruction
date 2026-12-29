# EXP271, Dec 29: predictions on the rented machine with the stored regressions of the Mac (fastpred.py): the last two chunks of the pair pool (poolpp_c3, poolpp_c2; the Mac goes on with chunk 2 at the same time). job145.sh: the pool of the likeliest pairs under the learned shares alone (poolpt, priortop.py).
# No Task 4 test recordings on the machine (f_*_6.npz there has te = zeros); the pictures are pairs of halves cut from the hosts' open font.
X=/tmp/siclink260; L=/workspace/siclink/out; export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8; cd /workspace/siclink || exit 1
python -m pip install -q --break-system-packages scipy pillow > /dev/null 2>&1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
for job in "poolpt _pt"; do set -- $job
  [ -f $X/$1.npz ] || { echo "no $1"; continue; }
  [ -f $L/e_mice2_6$2.npz ] && { echo "$1 already there"; continue; }
  A=$(date +%s)
  PYTHONPATH=scripts/exp260_task4 python -u scripts/exp262_new/fastpred.py $1 $2 u1,u2,u3,u4 0 whole > $L/pred$2.log 2>&1 && cp $X/e_mice1_6$2.npz $L/ && cp $X/e_mice2_6$2.npz $L/ && echo "$1 predicted in $(( $(date +%s) - A )) s, $(date +%H:%M)" || { echo "FAILED $1"; tail -n 8 $L/pred$2.log; }
done
rm -rf /tmp/siclink262; echo finished
