#!/bin/bash
# EXP271: fastpred.py in chunks of about 37,000 pictures, so that it needs about 1.5 GB instead of 7 GB on the busy Mac. usage: predchunks.sh pool tag [chunk]
set -e
cd /Volumes/pics/kaggle/SiClink/wt-o3q3w6
PY=/Users/mz/.venvs/siclink/bin/python; POOL=$1; TAG=$2; CH=${3:-37000}
N=$($PY -I - "$POOL" "$CH" <<'PYEOF'
import sys, numpy as np
z = np.load(f'/tmp/siclink260/{sys.argv[1]}.npz'); x = z['images']; ch = int(sys.argv[2]); k = 0
for a in range(2748, len(x), ch):
    np.savez(f'/tmp/siclink260/{sys.argv[1]}_c{k}.npz', images=np.concatenate([x[:2748], x[a:a + ch]])); k += 1
print(k)
PYEOF
)
for ((k=0; k<N; k++)); do
  if [ -f /tmp/siclink260/e_mice2_6${TAG}_c$k.npz ]; then echo "chunk $k of $N already there"; continue; fi      # a stopped run goes on where it was
  PYTHONPATH=scripts/exp260_task4 $PY scripts/exp262_new/fastpred.py ${POOL}_c$k ${TAG}_c$k u1,u2,u3,u4 0 whole 2>&1 | grep "share explained" | head -1
  echo "chunk $k of $N done $(date +%H:%M)"
done
$PY -I - "$POOL" "$TAG" "$N" <<'PYEOF'
import sys, os, numpy as np
pool, tag, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
for m in ('mice1', 'mice2'):
    e = [np.load(f'/tmp/siclink260/e_{m}_6{tag}_c{k}.npz') for k in range(n)]
    assert all(np.array_equal(e[0]['held'], x['held']) for x in e) and max(np.abs(e[0]['pred'][:2748].astype('f4') - x['pred'][:2748].astype('f4')).max() for x in e) < 1e-2
    pred = np.concatenate([e[0]['pred'][:2748]] + [x['pred'][2748:] for x in e])
    assert len(pred) == len(np.load(f'/tmp/siclink260/{pool}.npz')['code'])
    np.savez(f'/tmp/siclink260/e_{m}_6{tag}.npz', pred=pred, held=e[0]['held'], W=e[0]['W'])
    print(m, pred.shape)
for k in range(n):
    os.remove(f'/tmp/siclink260/{pool}_c{k}.npz')
    for m in ('mice1', 'mice2'): os.remove(f'/tmp/siclink260/e_{m}_6{tag}_c{k}.npz')
PYEOF
