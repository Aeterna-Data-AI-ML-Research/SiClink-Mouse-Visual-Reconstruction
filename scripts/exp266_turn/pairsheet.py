"""EXP266: the cross-mouse pairs of new shapes with the largest 'same picture' factor (samemice2.py, 20 repeats), believed picture of mouse 1 above that of mouse 2. Then the same for pairs in the middle.
A DIAGNOSIS on this computer.      usage: pairsheet.py out.png [n=24]"""
import sys
import numpy as np
from PIL import Image
out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 24
S = np.load('/tmp/siclink262/samemice2_S.npy'); z = {m: np.load(f'/tmp/siclink260/states_r4_{m}.npz') for m in ('mice1', 'mice2')}
bel = lambda m, s: (lambda b: b / max(b.max(), 1e-6) * 255)((z[m]['images'][z[m]['idx'][s]] >= 128).mean(0))
r = S.argmax(1); best = S.max(1); o = np.argsort(-best)
print('largest factors (mouse 1 shape, mouse 2 shape, factor):', ' '.join(f'{i}-{r[i]}:{best[i]:+.0f}' for i in o[:n]))
mid = o[len(o) // 2 - n // 2:len(o) // 2 + n // 2]; print('middle:', ' '.join(f'{i}-{r[i]}:{best[i]:+.0f}' for i in mid))
c = S.argmax(0); print('pairs that name each other:', int((c[r] == np.arange(300)).sum()), '| shapes of mouse 2 that are the best partner of some shape of mouse 1:', len(np.unique(r)), '| most often named:', np.sort(np.bincount(r, minlength=300))[-5:])
Sh = np.zeros((4 * 66 + 8, n * 66), 'u1')
for a, i in enumerate(o[:n]):
    Sh[1:65, a * 66 + 1:a * 66 + 65] = bel('mice1', i); Sh[67:131, a * 66 + 1:a * 66 + 65] = bel('mice2', r[i])
for a, i in enumerate(mid):
    Sh[140:204, a * 66 + 1:a * 66 + 65] = bel('mice1', i); Sh[206:270, a * 66 + 1:a * 66 + 65] = bel('mice2', r[i])
Image.fromarray(Sh).save(out)
