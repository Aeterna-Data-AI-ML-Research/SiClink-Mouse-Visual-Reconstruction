"""EXP252: recover the reusable prototype images from the published v10 Task 3 predictions (CC BY 4.0, AlexBingo).
An image that is not a training glyph but is used for several different trials is a prototype."""
import numpy as np
from nc import OUT, pictures
z = np.load(OUT / 't3_test_images.npz'); x = z['v10']; g = (pictures()[0] >= 128).astype('B') * 255
K = {a.tobytes() for a in g}; cnt = {}
for a in x: k = a.tobytes(); cnt[k] = cnt.get(k, 0) + 1
gl = sum(v for k, v in cnt.items() if k in K); rep = sorted(((v, k) for k, v in cnt.items() if k not in K and v > 1), reverse=True); one = sum(v == 1 for k, v in cnt.items() if k not in K)
c = np.array([v for v, _ in rep]); print('rows: training glyph', gl, '| repeated prototype', c.sum(), 'from', len(c), 'images | one-off synthesised', one)
print('prototype rows covered by top 20/40/80/160', [round(float(c[:n].sum() / c.sum()), 3) for n in (20, 40, 80, 160)])
P = np.stack([np.frombuffer(k, 'B').reshape(64, 64) for _, k in rep]); print('grey levels per prototype', np.median([len(np.unique(p)) for p in P]), 'mean ink', (P / 255).mean().round(3))
np.savez(OUT / 'protos.npz', images=P, count=c)
