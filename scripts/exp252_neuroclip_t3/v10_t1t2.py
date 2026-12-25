"""EXP252: internal consistency of the published v10 Task 1 and Task 2 images."""
import csv, sys, json, numpy as np
from pathlib import Path
from collections import Counter
from nc import DATA, pictures
V = Path(sys.argv[1]); pic = pictures()[0]
z = np.load(V / 'own_pixels.npz', allow_pickle=False); own = {s: i for i, s in enumerate(z['sample_ids'].tolist())}; im = z['images']; img = {}
for r in csv.DictReader(open(V / 'predictions_index.csv')):
    s = r['sample_id']
    if s in own: img[s] = im[own[s]]
    else:
        p = pic[int(r['char_idx'])]; img[s] = np.uint8(p >= 128) * 255 if r['form'] == 'bin' else p
cat = json.loads((DATA / 'catalog.json').read_text()); g = {(np.uint8(p >= 128) * 255).tobytes(): i for i, p in enumerate(pic)}; out = {}
for t in ('task1', 'task2'):
    tot = Counter()
    for b in [b for b in cat['blocks'] if b.get('task') == t]:
        with np.load(DATA / b['path']) as q: ids = [str(s) for s in q['sample_ids']]
        k = [img[s].tobytes() for s in ids]; c = Counter(k); tot.update(c); out[f"{t}_{b['mouse']}_{b['session']}"] = np.stack([img[s] for s in ids])
        print(t, b['mouse'], b['session'], 'samples', len(k), 'distinct images', len(c), '| used once', sum(v == 1 for v in c.values()), '| training glyph', sum(x in g for x in k))
    print(' ', t, 'distinct over all recordings', len(tot), 'use counts', sorted(Counter(tot.values()).items())[:14], 'binary', np.mean([set(np.frombuffer(k, 'B').tolist()) <= {0, 255} for k in tot]).round(3))
np.savez(Path(sys.argv[2]) / 'v10_t1t2.npz', **out)
