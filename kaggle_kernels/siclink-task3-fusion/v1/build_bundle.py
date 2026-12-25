"""Build the private dataset for the Task 3 fusion notebook. No competition file and no v10 prediction is included.

  scores_{mouse}_{session}.npz   test-trial scores of five decoder groups [2748 trials, 2748 glyphs], float16, best glyph = 0
  generator.pt, similarity.npy   image generator weights, learned glyph-to-glyph OCF table (0-255 would lose accuracy, so float16)
  reference_task3.npz            Task 3 pixels of the scored package, used only to verify the notebook's output
"""
import hashlib, json, shutil, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
from nc import OUT, N
from fuse4 import PUB
from final import ids_of
D = Path(sys.argv[1]); D.mkdir(parents=True, exist_ok=True); H = {}
GROUP = dict(neuroclip=('anscombe_test_mg_sd0', 'anscombe_test_mg_sd1_t1', 'anscombe_full_sd2_t1'), crossmouse=('cross_test_sd0', 'cross_test_sd1_t1'))
top = lambda x: (x - x.max(1, keepdims=True)).astype('f2')
for m in ('mice1', 'mice2'):
    for j in range(4):
        z = {'exp70': top(np.log(np.maximum(np.load(PUB / f'test_{m}_{j}.npz')['posterior'].astype('f4'), 1e-12)))}
        for k in ('5', '10'): z['cnn' + k] = top(np.load(PUB / f'lik_test_{m}_{k}_{j}.npy').astype('f4'))
        for g, names in GROUP.items(): z[g] = top(np.mean([np.load(OUT / f'll_{m}_{n}.npy', mmap_mode='r')[j] for n in names], 0).astype('f4'))
        assert all(v.shape == (N, N) and np.isfinite(v).all() for v in z.values()); np.savez(D / f'scores_{m}_session{j+1}.npz', ids=ids_of(m, j), **z); print(m, j + 1, {k: round(float(v.min()), 1) for k, v in z.items()}, flush=True)
shutil.copyfile(OUT / 'synth_f_all3+h_sd0.pt', D / 'generator.pt'); np.save(D / 'similarity.npy', np.load(OUT / 'table2.npy').astype('f2'))
img = np.load(OUT / 'synth_h_sdft.npz')['images'].reshape(2, 4, N, 64, 64); out = np.zeros((8 * N, 64, 64), 'u1')
for a, m in enumerate(('mice1', 'mice2')):
    for j in range(4): out[[int(s.split('pic')[1]) for s in ids_of(m, j)]] = img[a, j]
np.savez_compressed(D / 'reference_task3.npz', images=out)
for f in sorted(D.iterdir()):
    if not f.name.startswith('._') and f.suffix != '.json': H[f.name] = dict(bytes=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
(D / 'MANIFEST.json').write_text(json.dumps(H, indent=1)); print('total MB', round(sum(v['bytes'] for v in H.values()) / 1e6))
