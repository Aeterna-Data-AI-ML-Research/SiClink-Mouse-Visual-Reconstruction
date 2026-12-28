"""EXP262: many more recombined characters, made as kinds 5 (halves of two characters) and 6 (a half replaced twice) of pool2.py, with another seed. The 343 check characters are never material. No test recording is read.
writes /tmp/siclink260/halfpool.npz: images (first the 2,748 training characters), fam (0 halves, 1 thirds)      usage: halfpool.py halves thirds [seed=31]"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp260_task4'))
from pool import cut
from pool2 import swap
T, t0, dev = Path('/tmp/siclink260'), time.time(), 'cuda' if torch.cuda.is_available() else 'mps'
n5, n6, seed = int(sys.argv[1]), int(sys.argv[2]), int(dict(a.split('=') for a in sys.argv[3:]).get('seed', 31))
p = np.load(T / 'pool.npz')
img, kind = p['images'], p['kind']
held, rng = np.random.default_rng(9).permutation(2748)[:343], np.random.default_rng(seed)
base = img[np.setdiff1d(np.flatnonzero(kind < 2), held)]
B = torch.tensor(base, device=dev).float() / 255
t = lambda a: torch.as_tensor(a, device=dev)
ok, out, fam = [cut(base, ax) for ax in (0, 1)], [], []
for q, (n, times) in enumerate(((n5, 1), (n6, 2))):
    for s in range(0, n, 20000):
        for ax in (0, 1):
            c = min(20000, n - s) // 2
            pos, ink = ok[ax]
            good = np.flatnonzero(ink <= 2)
            i, j = rng.choice(good, c), rng.choice(good, c)
            x = swap(B[t(i)], B[t(j)], ax, t(pos[i]), t(pos[j]), dev)
            if times == 2:
                pp, _ = cut((x * 255).round().byte().cpu().numpy(), 1 - ax)
                pos2, ink2 = ok[1 - ax]
                j = rng.choice(np.flatnonzero(ink2 <= 2), c)
                x = swap(x, B[t(j)], 1 - ax, t(pp), t(pos2[j]), dev)
            out.append((x * 255).round().byte().cpu().numpy())
            fam.append(np.full(c, q))
new = np.concatenate(out)
np.savez(T / 'halfpool.npz', images=np.concatenate([img[:2748], new]), fam=np.r_[np.full(2748, -1), np.concatenate(fam)])
print(f'{len(new)} images, ink halves {(new[:4000] >= 128).mean():.3f}, thirds {(new[-4000:] >= 128).mean():.3f}, different {len(np.unique(np.packbits(new[::20] >= 128, axis=-1).reshape(len(new[::20]), -1), axis=0))} of {len(new[::20])} looked at | {time.time() - t0:.0f}s')
