"""verify4.py submission.csv [other.csv]     checks a four-task file (30,800 rows) by itself, and pixel by pixel against another one where both have the row"""
import base64, csv, hashlib, io, sys
import numpy as np
from PIL import Image
N = (('task1', 2720), ('task2', 5496), ('task3', 21984), ('task4', 600))
def read(p):
    d = {}
    with open(p, newline='') as f:
        r = csv.DictReader(f); assert r.fieldnames == ['sample_id', 'prediction'], r.fieldnames
        for q in r:
            x = Image.open(io.BytesIO(base64.b64decode(q['prediction'], validate=True))); assert x.format == 'PNG' and x.mode == 'L' and x.size == (64, 64)
            assert q['sample_id'] not in d; d[q['sample_id']] = np.asarray(x)
    return d
a = read(sys.argv[1]); want = [f'test_{t}_pic{i}' for t, n in N for i in range(n)]
assert list(a) == want and len(a) == 30800, 'ids'
x = np.stack(list(a.values())); assert (x.max((1, 2)) >= 128).all(), 'blank image'
b = read(sys.argv[2]) if len(sys.argv) > 2 else {}
for t, n in N:
    k = [f'test_{t}_pic{i}' for i in range(n)]; c = [i for i in k if i in b]
    print(f'{t}: {n} images, {len({a[i].tobytes() for i in k})} different, mean ink {np.mean([a[i].mean() for i in k]) / 255:.3f}' + (f'; same as in the other file {np.mean([(a[i] == b[i]).all() for i in c]):.4f} of {len(c)}' if c else ''))
print('pixel sha256', hashlib.sha256(x.tobytes()).hexdigest()); print('VERIFIED')
