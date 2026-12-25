"""EXP252: how often do the submitted EXP243 and published v10 images name the same character in Tasks 1 and 2? No labels used."""
import csv, io, base64, zipfile, json, sys
import numpy as np
from PIL import Image
from nc import DATA, OUT, REPO, pictures
Z = REPO.parent / 'Untitled/submissions/exp243_t3_exact_gray/kaggle_submission.zip'
v = np.load(OUT / 'v10_t1t2.npz'); cat = json.loads((DATA / 'catalog.json').read_text()); ours = {}
with zipfile.ZipFile(Z) as z:
    csv.field_size_limit(10**7)
    for r in csv.DictReader(io.TextIOWrapper(z.open([n for n in z.namelist() if n.endswith('.csv')][0]))):
        if r['sample_id'].startswith(('test_task1', 'test_task2')): ours[r['sample_id']] = np.array(Image.open(io.BytesIO(base64.b64decode(r['prediction']))))
def cosine(a, b):
    a, b = [x.reshape(len(x), -1).astype('f4') for x in (a, b)]; a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-6)
out = {}
for t in ('task1', 'task2'):
    for b in sorted([b for b in cat['blocks'] if b.get('task') == t], key=lambda b: (b['mouse'], b['session'])):
        with np.load(DATA / b['path']) as q: ids = [str(s) for s in q['sample_ids']]
        k = f"{t}_{b['mouse']}_{b['session']}"; e = np.stack([ours[s] for s in ids]); a = v[k]; c = cosine(a, e); out[k] = e; out[k + '_ids'] = np.array(ids)
        same = ((a >= 128) == (e >= 128)).all((1, 2)); bins = np.histogram(c, [-1, .3, .5, .7, .8, .9, .97, 1.01])[0]
        print(k, 'identical', same.mean().round(3), '| pixel corr > .8', (c > .8).mean().round(3), '| corr histogram <.3 .5 .7 .8 .9 .97 1:', bins.tolist(), '| our distinct', len({x.tobytes() for x in e}))
np.savez(OUT / 'ours_t1t2.npz', **out)
