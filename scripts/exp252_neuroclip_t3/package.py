"""EXP252: build and check a submission package locally. Never submits.

  python package.py NAME POSTNAME --synth SYNTHNAME --cut1 C --cut2 C     Task 3 from post_{POSTNAME}_*; trials whose highest posterior is
                                                                          below the mouse's cut get the generated image, others the best glyph
Tasks 1 and 2 are the published v10 images (CC BY 4.0) or, with --t12 ours, our EXP243 images; pixels unchanged either way. The PNG zip is converted by the official adapter.
"""
import argparse, base64, csv, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from nc import DATA, N, OUT, REPO, pictures
from final import ids_of
sys.path.insert(0, str(REPO / 'sources/kaggle_submission_adapter'))
from convert_to_kaggle import COUNTS, convert
ALLOW_KAGGLE_SUBMIT = False
assert ALLOW_KAGGLE_SUBMIT is False


def png(x):
    b = io.BytesIO(); Image.fromarray(x).save(b, format='PNG'); return b.getvalue()


def main():
    a = argparse.ArgumentParser(); a.add_argument('name'); a.add_argument('post'); a.add_argument('--synth', default=''); a.add_argument('--t12', default='v10', choices=('v10', 'ours'), help='Task 1 and 2 images: published v10 or our EXP243'); a.add_argument('--cut1', type=float, default=0.); a.add_argument('--cut2', type=float, default=0.); a = a.parse_args()
    img, src = {}, {}; v = np.load(OUT / f'{a.t12}_t1t2.npz'); cat = json.loads((DATA / 'catalog.json').read_text())['blocks']
    for t in ('task1', 'task2'):
        for b in [b for b in cat if b.get('task') == t]:
            with np.load(DATA / b['path']) as q: ids = [str(s) for s in q['sample_ids']]
            k = f"{t}_{b['mouse']}_{b['session']}"
            if a.t12 == 'ours': assert [str(q) for q in v[k + '_ids']] == ids
            for s, x in zip(ids, v[k]): assert s not in img; img[s] = x; src[s] = a.t12
    pix = (pictures()[0] >= 128).astype('u1') * 255; u = np.load(OUT / 'table2.npy').astype('f4'); syn = np.load(OUT / f'{a.synth}.npz')['images'].reshape(2, 4, N, 64, 64) if a.synth else None; old = np.load(OUT / 't3_test_images.npz')['v10']; same = []
    for k, m in enumerate(('mice1', 'mice2')):
        for j in range(4):
            P = np.load(OUT / f'post_{a.post}_{m}_{j}.npy').astype('f4'); assert P.shape == (N, N) and np.isfinite(P).all(); x = pix[(P @ u.T).argmax(1)].copy(); g = P.max(1) < (a.cut1, a.cut2)[k]
            if syn is not None: x[g] = syn[k, j][g]
            else: assert not g.any()
            ids = ids_of(m, j); same.append(np.mean([(x[i] == old[int(s.split('pic')[1])]).all() for i, s in enumerate(ids)])); print(m, j, 'generated', g.mean().round(3), 'identical to v10', same[-1].round(3), 'ink', (x / 255.).mean().round(3), 'blank', int((x.max((1, 2)) < 128).sum()), flush=True)
            for i, s in enumerate(ids): assert s not in img; img[s] = x[i]; src[s] = 'generated' if g[i] else 'glyph'
    rows = [(t, f'test_{t}_pic{i}') for t, n in COUNTS.items() for i in range(n)]; assert set(img) == {s for _, s in rows} and len(rows) == 30200; D = REPO / 'submissions' / a.name; D.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(D / 'submission.zip', 'x') as z:
        for t, s in rows: assert img[s].dtype == np.uint8 and img[s].shape == (64, 64); z.writestr(f'{t}/{s}.png', png(img[s]))
    n = convert(D / 'submission.zip', D / 'kaggle_submission.zip')
    with zipfile.ZipFile(D / 'kaggle_submission.zip') as z, z.open('submission.csv') as f:         # read back what would be uploaded
        R = list(csv.DictReader(io.TextIOWrapper(f, newline='')))
    assert n == len(R) == 30200 and [r['sample_id'] for r in R] == [s for _, s in rows]
    for r in R:
        q = Image.open(io.BytesIO(base64.b64decode(r['prediction']))); assert q.mode == 'L' and q.size == (64, 64) and (np.asarray(q) == img[r['sample_id']]).all()
    sha = hashlib.sha256((D / 'kaggle_submission.zip').read_bytes()).hexdigest(); info = dict(name=a.name, posterior=a.post, synth=a.synth, cuts=[a.cut1, a.cut2], sha256=sha, sources={k: sum(x == k for x in src.values()) for k in (a.t12, 'glyph', 'generated')}, task3_identical_to_v10=float(np.mean(same)), submitted=False)
    (D / 'manifest.json').write_text(json.dumps(info, indent=2)); print('verified', n, 'rows', info)


if __name__ == '__main__': main()
