"""EXP262: do the real shapes come from a LIST of real characters? Evidence of a list = mean likelihood over its light pictures (ink .11 to .21; corrected error, temperature 1.5) for every one of the 300 shapes.
Lists: levels 1, 2, 3 of the hosts' table of 8,105, the other characters of the first Unicode block, extension A, extensions B to J.   Yardstick: 300 shapes simulated from each list, true picture left in / struck out.
A DIAGNOSIS on this computer, nothing is fed back.      usage: lists.py mouse"""
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]; D = Path('/tmp/siclink262'); U = Path('/Volumes/pics/kaggle/SiClink/Untitled'); N = 2748; rng = np.random.default_rng(0)
nf = D / 'names.npz'
p = np.load(T / 'pool.npz'); n0 = int((p['kind'] <= 1).sum())
if not nf.exists():
    h = lambda a: [v.tobytes() for v in np.packbits(np.asarray(a) >= 128, axis=-1).reshape(len(a), -1)]
    tab = open(U / '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); w = {}
    for f in sorted((U / 'runs/exp227_cleanroom_t1').glob('rest*.npz')):
        if f.name.startswith('._'): continue
        z = np.load(f)
        for b, c in zip(h(z['images']), z['chars']): w.setdefault(b, str(c))
    for b, c in zip(h(np.load(U / 'runs/exp227_cleanroom_t1/level1.npy')), tab): w[b] = c
    names = np.array([w.get(b, '?') for b in h(p['images'][:n0])]); np.savez(nf, names=names, table=np.array(tab)); print('unnamed', int((names == '?').sum()), 'of', n0)
q = np.load(nf); names, tab = q['names'], q['table']; lev = {c: 1 + (i >= 3500) + (i >= 6500) for i, c in enumerate(tab)}
code = np.array([ord(c) for c in names]); rare = np.load(R / 'runs/exp262/cloud20/plango.npz'); rc = rare['code'].astype(int)
L_ = np.array([lev.get(c, 0) for c in names]); known = np.arange(n0) < N
lst = np.where(known, 'training', np.where(L_ == 1, 'level 1, rest', np.where(L_ == 2, 'level 2', np.where(L_ == 3, 'level 3', np.where((code >= 0x4e00) & (code <= 0x9fff), 'block 1, rest', np.where((code >= 0x3400) & (code <= 0x4dbf), 'ext A', 'ext B+ font'))))))
lst = np.r_[lst, np.full(len(rc), 'ext B-J rare')]; allc = np.r_[code, rc]
d = data(m, 6, '_famb', 300, .5, None, 'oofu'); Q, noise = d['Q'].astype('f4'), d['noise']
D_ = np.sqrt(np.load(D / f'errfix_{m}.npz')['ratio']); r0 = d['res']; C0 = r0.T @ r0 / len(r0); C0 = .2 * C0 + .8 * np.diag(np.diag(C0)) - np.diag(noise**2 / 5)
l_, q_ = np.linalg.eigh(C0); L = np.linalg.cholesky(np.linalg.inv(D_[:, None] * ((q_ * l_.clip(1e-4)) @ q_.T) * D_ + np.diag(noise**2 / 20))).astype('f4')
P = np.concatenate([d['P'][:n0], np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy').astype('f4')]) @ L; q = Q @ L
ink = np.r_[(p['images'][:n0] >= 128).mean((1, 2)), (rare['images'] >= 128).mean((1, 2))]; ok = (ink > .11) & (ink < .21)
TT = 1.5
def lme(a): x = a.max(-1, keepdims=True); return x[..., 0] + np.log(np.exp(a - x).mean(-1))
def ev(q, W): return (q @ W.T - .5 * (W**2).sum(1)) / TT
K = ['training', 'level 1, rest', 'level 2', 'level 3', 'block 1, rest', 'ext A', 'ext B-J rare']; J = {k: np.flatnonzero((lst == k) & ok) for k in K}; J = {k: v for k, v in J.items() if len(v) > 60}
def row(n, q, out=None):
    o = []
    for j in J.values():
        e = ev(q, P[j])
        if out is not None:
            for a in range(0, len(q), 100): e[a:a + 100][((P[out[a:a + 100]][:, None] - P[j][None])**2).sum(-1) < 12] = -1e9
        o.append(lme(e))
    o = np.array(o); b = np.exp(o - o.max(0)); b /= b.sum(0)
    print(f'   {n:28s} ' + ' | '.join(f'{k[:13]} {v.mean():.0%}' for k, v in zip(J, b)) + f' | best list wins by over 3: {np.mean(np.sort(o, 0)[-1] - np.sort(o, 0)[-2] > 3):.0%}', flush=True)
if __name__ == '__main__':
    print(f'{m}: light pictures per list', {k: len(v) for k, v in J.items()}, '| belief per list, every list the same total weight')
    row('REAL', q)
    for k, j in J.items():
        i = rng.choice(j, 200); x = P[i] + rng.normal(size=(200, 300)).astype('f4'); row('sim. ' + k, x); row('   true picture struck out', x, i)
