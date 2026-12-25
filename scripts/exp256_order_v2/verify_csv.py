"""verify_csv.py kaggle_submission.csv local_submission.csv   the file Kaggle produced against the one made here, pixel by pixel"""
import base64, csv, hashlib, io, sys
import numpy as np
from PIL import Image
def read(p):
    ids, X = [], []
    with open(p, newline='') as f:
        r = csv.DictReader(f); assert r.fieldnames == ['sample_id', 'prediction'], r.fieldnames
        for q in r:
            x = Image.open(io.BytesIO(base64.b64decode(q['prediction'], validate=True))); assert x.format == 'PNG' and x.mode == 'L' and x.size == (64, 64); ids.append(q['sample_id']); X.append(np.asarray(x))
    return ids, np.stack(X)
want = [f'test_{t}_pic{i}' for t, n in (('task1', 2720), ('task2', 5496), ('task3', 21984)) for i in range(n)]
(a, x), (b, y) = read(sys.argv[1]), read(sys.argv[2])
assert a == want and b == want, 'ids'; assert len(a) == 30200 and (x.max((1, 2)) >= 128).all(), 'blank image'
d = np.abs(x.astype(int) - y.astype(int)); print('rows', len(a), '| pixels identical', round(float((d == 0).mean()), 5), '| mean difference', round(float(d.mean()), 4), '| images with a gap above 32:', int((d.max((1, 2)) > 32).sum()))
for t in ('task1', 'task2', 'task3'):
    k = np.array([t in i for i in a]); print(' ', t, int(k.sum()), 'images, identical', round(float((d[k].max((1, 2)) == 0).mean()), 4), '| distinct', len({q.tobytes() for q in x[k]}))
print('pixel sha256', hashlib.sha256(x.tobytes()).hexdigest()); assert d.mean() < .5; print('VERIFIED')
