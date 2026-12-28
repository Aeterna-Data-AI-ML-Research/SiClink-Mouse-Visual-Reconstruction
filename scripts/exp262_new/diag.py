"""EXP262: shared loader of the diagnoses of the real shapes (corrected model error). First call per mouse writes uncompressed copies to /tmp/siclink262/diag/, later calls take a second.
load(mouse) -> dict: P predictions of the 343,393 practice pictures in units of the total error at 20 trials (memory map), q the 300 real shapes, L the turning matrix (x @ L), ink, lab, fam.  Only for diagnoses on this computer."""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; D = Path('/tmp/siclink262'); C = D / 'diag'
def load(m):
    if not (C / f'q_{m}.npy').exists():
        C.mkdir(exist_ok=True); sys.path.insert(0, str(R / 'scripts/exp260_task4')); from dec import data
        d = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, noise = d['Q'].astype('f4'), d['noise']
        D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / 5)
        l, q = np.linalg.eigh(C0); L = np.linalg.cholesky(np.linalg.inv(D_[:, None] * ((q * l.clip(1e-4)) @ q.T) * D_ + np.diag(noise**2 / 20))).astype('f4')
        np.save(C / f'P_{m}.npy', np.load(D / f'up_b/b_{m}.npz')['P'].astype('f4') @ L); np.save(C / f'L_{m}.npy', L)
        z = np.load(D / 'up_b/b_img.npz'); b = np.unpackbits(z['bits'], axis=1); np.save(C / 'ink.npy', b.mean(1).astype('f4')); np.save(C / 'lab.npy', z['lab'].astype('i4')); np.save(C / 'fam.npy', z['fam'].astype('U20')); np.save(C / 'bits.npy', z['bits'])
        np.save(C / f'q_{m}.npy', Q @ L)
    g = lambda n, mm=None: np.load(C / f'{n}.npy', mmap_mode=mm)
    return dict(P=g(f'P_{m}', 'r'), q=g(f'q_{m}'), L=g(f'L_{m}'), ink=g('ink'), lab=g('lab'), fam=[str(x) for x in g('fam')], bits=g('bits', 'r'))
def lme(a): x = a.max(-1, keepdims=True); return x[..., 0] + np.log(np.exp(a - x).mean(-1))
def ev(q, W, T=1.5): return (q @ W.T - .5 * (W**2).sum(1)) / T
def em(l, w=None, pull=.2):
    """shares from log evidences [shapes, groups]"""
    l = np.exp(l - l.max(1, keepdims=True)); K = l.shape[1]; w = np.full(K, 1 / K) if w is None else w; pi = w.copy()
    for _ in range(400): r = pi * l; r /= r.sum(1, keepdims=True); pi = (r.sum(0) + pull * w * K) / (len(l) + pull * K)
    return pi
if __name__ == '__main__':
    for m in ('mice1', 'mice2'): print(m, load(m)['P'].shape)
