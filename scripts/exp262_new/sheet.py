"""EXP262: all 300 final drawings of a mouse, ordered so that shapes with similar measured responses stand next to each other (average linkage).      A DIAGNOSIS on this computer; to look at, nothing is changed by hand.      usage: sheet.py mouse [final=m]"""
import sys
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw
from scipy.cluster.hierarchy import linkage, leaves_list, fcluster
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; fin = dict(a.split('=') for a in sys.argv[2:]).get('final', 'm')
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, noise = d['Q'], d['noise']; k = 100
z = Q[:, :k] / (noise[:k] * np.sqrt(2 / 20)) / k**.5; Z = linkage(z, 'average', optimal_ordering=True); o = leaves_list(Z)
f = np.load(R / f'runs/exp260_task4/final_{m}_{fin}.npz'); print({x: f[x].shape for x in f.files}); X = f[[x for x in f.files if f[x].ndim == 3][0]]
X = (X * 255 if X.dtype.kind == 'f' else X).astype('u1')
for h in (1.1, 1.3, 1.6, 2.):
    c = fcluster(Z, h**.5, 'distance'); n = np.bincount(c)[1:]; print(f'   groups within {h} noise units: {len(n)}; sizes ' + ' '.join(f'{s}:{(n == s).sum()}' for s in sorted(set(n))))
W = 20; im = Image.new('L', (W * 70, (300 // W) * 80), 40); dr = ImageDraw.Draw(im); g = fcluster(Z, 1.6**.5, 'distance')
for a, i in enumerate(o):
    y, x = divmod(a, W); im.paste(Image.fromarray(X[i]), (x * 70 + 3, y * 80 + 12)); dr.text((x * 70 + 3, y * 80), f'{i}', fill=255 if a and g[i] == g[o[a - 1]] else 120)
im.save(f'/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/sheet_{m}.png')
