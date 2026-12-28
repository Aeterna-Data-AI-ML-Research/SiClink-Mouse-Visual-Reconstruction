"""EXP266: the hosts' 340 Task 1 characters (left out of pool.npz, so never among the Task 4 candidates in changed form) as they are and under the nine changes. Pictures: our own Task 1 answers in the built package
(340 distinct pictures; they are the hosts' characters if our Task 1 is right).      usage: mirror3.py submission.csv   ->   /tmp/siclink260/poolmr3.npz   (code = change * 100000 + number of the Task 1 character; change 0 = unchanged)"""
import sys, csv, base64, io
import numpy as np
from PIL import Image
csv.field_size_limit(10**9)
pics = {}
for r in csv.DictReader(open(sys.argv[1])):
    if r['sample_id'].startswith('test_task1_'):
        a = np.array(Image.open(io.BytesIO(base64.b64decode(r['prediction']))).convert('L')); pics.setdefault(a.tobytes(), a)
X = np.stack(list(pics.values())); print(len(X), 'distinct Task 1 pictures; ink', round(float((X >= 128).mean()), 4), '| values', np.unique(X)[:6], np.unique(X)[-3:])
ys = (X >= 128).any(2); xs = (X >= 128).any(1); h = ys.sum(1); w = xs.sum(1); print('height', h.mean().round(1), 'width', w.mean().round(1))
tr = np.load('/tmp/siclink260/pool.npz')['images'][:2748]; print('training pictures: ink', round(float((tr >= 128).mean()), 4))
CH = {0: lambda a: a, 1: lambda a: a[:, :, ::-1], 2: lambda a: a[:, ::-1], 3: lambda a: np.rot90(a, 1, (1, 2)), 4: lambda a: np.rot90(a, 2, (1, 2)), 5: lambda a: np.rot90(a, 3, (1, 2)),
      6: lambda a: a.transpose(0, 2, 1), 7: lambda a: np.rot90(a, 2, (1, 2)).transpose(0, 2, 1), 8: lambda a: np.roll(a, 32, 2), 9: lambda a: np.roll(a, 32, 1)}
out, code = [tr], [np.full(2748, -1)]
for k, f in CH.items():
    out.append(np.ascontiguousarray(f(X))); code.append(k * 100000 + np.arange(len(X)))
np.savez('/tmp/siclink260/poolmr3.npz', images=np.concatenate(out), code=np.concatenate(code)); print(sum(len(o) for o in out), 'pictures')
