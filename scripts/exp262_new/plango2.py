"""EXP262: are the new Task 4 shapes rare characters outside the hosts' font (plango.py)? Predicted responses of the 72,500 pictures added to the practice set (as fonts2.py).
Best image of all is a rare character: share; lead of the best rare character over the best practice image. Yardsticks at 20 repeats: shapes simulated from the rare characters (truth in the set), from their light ones, and from other font characters.
Then the whole set (as moments.py): Frechet distance of the 300 measured responses to 300 simulated ones of a sort, minus that of the sort to itself.
A DIAGNOSIS on this computer; nothing is fitted to the test recordings.      usage: plango2.py mouse cloud_dir"""
import sys
import time
import numpy as np
from pathlib import Path
from scipy.linalg import sqrtm
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m, CL = time.time(), sys.argv[1], Path(sys.argv[2])
rng = np.random.default_rng(4)
z = np.load(CL / 'plango.npz')
code, IM = z['code'], z['images']
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
C = np.load(CL / f'hvP_{m}_0.npy').astype('f4')
assert len(C) == len(code), (len(C), len(code))
M, kind, NP = P.shape[1], np.load(T / 'pool.npz')['kind'], len(P)
ALL = np.concatenate([P, C]).astype('f4')
ink = (IM >= 128).mean((1, 2))
Ip = np.load(T / 'pool.npz')['images']
inkp = (Ip >= 128).mean((1, 2))
BL = [('B', 0x20000, 0x2A6DF), ('C-F, I', 0x2A700, 0x2F7FF), ('supplement', 0x2F800, 0x2FA1F), ('G, H, J', 0x30000, 0x3347F)]
print(f'{m}: {len(C)} rare characters added to {NP} practice images, share {len(C) / len(ALL):.1%}; ink {ink.mean():.3f}, light ones (< .18) {np.mean(ink < .18):.1%} (other font characters {np.mean(inkp[kind == 1] < .18):.1%}) | {time.time() - t0:.0f}s', flush=True)


def run(name, q, K, truth=None):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K)).astype('f4')
    XA = ALL @ A
    h = .5 * (XA * ALL).sum(1)
    e = np.concatenate([(q[i:i + 64].astype('f4') @ XA.T - h) for i in range(0, len(q), 64)])
    lead, best = e[:, NP:].max(1) - e[:, :NP].max(1), e.argmax(1)
    c = code[e[:, NP:].argmax(1)]
    s = f'   {name:56s} best of all is a rare character {np.mean(best >= NP):5.1%} | lead {lead.mean():+6.2f}, above 0 / 3 / 8: {np.mean(lead > 0):.0%} / {np.mean(lead > 3):.0%} / {np.mean(lead > 8):.0%} | ink of the best rare one {ink[e[:, NP:].argmax(1)].mean():.3f}'
    if truth is not None:
        rk = (e > e[np.arange(len(e)), truth][:, None]).sum(1)
        s += f' | TRUE one first {np.mean(rk == 0):.0%}'
    else:
        s += ' | blocks of the best rare one ' + ' '.join(f'{n} {np.mean((c >= a) & (c <= b)):.0%}' for n, a, b in BL)
    print(s, flush=True)
    return lead, e[:, NP:].argmax(1)


Z = np.load(T / f'f_{m}_6.npz')['te'].astype('f4')
Z = (Z.reshape(-1, Z.shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']
sim = lambda idx, K: ALL[idx] + rng.normal(size=(len(idx), M)).astype('f4') @ H.T + rng.normal(size=(len(idx), M)).astype('f4') * noise / K**.5
print('   share of the pictures by block ' + ' '.join(f'{n} {np.mean((code >= a) & (code <= b)):.0%}' for n, a, b in BL))
run('check characters, 5 repeats', Y[held], 5)
run('real shapes, 5 of their repeats', np.stack([Z[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)]), 5)
lead, bc = run('REAL SHAPES, 20 repeats', Q, 20)
al = NP + rng.choice(len(C), 300, replace=False)
li = NP + rng.choice(np.flatnonzero(ink < .18), 300, replace=False)
fo = rng.choice(np.flatnonzero(kind == 1), 300, replace=False)
fl = rng.choice(np.flatnonzero((kind == 1) & (inkp < .18)), 300, replace=False)
run('simulated from the rare characters, 20', sim(al, 20), 20, al)
run('simulated from the light rare characters, 20', sim(li, 20), 20, li)
run('simulated from other font characters, 20', sim(fo, 20), 20, fo)
run('simulated from light other font characters, 20', sim(fl, 20), 20, fl)
print('   the 30 largest leads of real shapes: ' + ' '.join(f'{chr(code[bc[i]])}{lead[i]:+.0f}' for i in np.argsort(-lead)[:30]), flush=True)
# the set as a whole
K = 25
Sg = H @ H.T + np.diag(noise**2 / 20)
Wh = np.linalg.inv(np.linalg.cholesky(Sg)).T
U = np.linalg.eigh(np.cov((P[::3] @ Wh).T))[1][:, ::-1][:, :K]
B = Wh @ U
def fre(a, b):
    ma, mb, ca, cb = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
    return float(((ma - mb)**2).sum() + np.trace(ca + cb - 2 * np.real(sqrtm(ca @ cb))))
sorts = {'known training characters': np.flatnonzero(kind == 0), 'other font characters': np.flatnonzero(kind == 1), 'light other font characters': np.flatnonzero((kind == 1) & (inkp < .18)), 'rare characters': NP + np.arange(len(C)),
         'rare characters, light (< .18)': NP + np.flatnonzero(ink < .18), 'rare characters, very light (< .15)': NP + np.flatnonzero(ink < .15)}
q = Q @ B
for n, i in sorts.items():
    S = [sim(rng.choice(i, 300, replace=len(i) < 300), 20) @ B for _ in range(12)]
    self_ = np.mean([fre(S[k], S[k + 6]) for k in range(6)])
    print(f'   whole set, distance of the real shapes to {n:38s} {np.mean([fre(q, s) for s in S]) - self_:+.1f}', flush=True)
print(f'   {time.time() - t0:.0f}s')
