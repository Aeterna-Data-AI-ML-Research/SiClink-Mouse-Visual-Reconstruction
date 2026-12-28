"""EXP262: were the new Task 4 shapes made from the hosts' TASK 1 characters (same ink and size)? Evidence of whole characters and of their variants with strokes removed or exchanged (strokeout.py), summed by the kind of the parent: training 2,748,
Task 1 set, other 412 of the table. Control: 300 simulated light shapes of rare Unicode characters. A DIAGNOSIS on this computer.      usage: parent.py mouse"""
import json
import sys
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
m = sys.argv[1]
rng = np.random.default_rng(3)
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, noise, H, Q = d['P'], d['noise'], d['H'], d['Q']
M = P.shape[1]
U = '/Volumes/pics/kaggle/SiClink/Untitled/'
cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines()[:3500]
gray = np.zeros(3500, bool); gray[np.array(json.load(open(U + 'runs/exp227_cleanroom_t1/match.json'))['gray_indices'])] = True
zc = np.load('/tmp/siclink262/cand.npz', allow_pickle=True)
print('cand.npz', {k: zc[k].shape for k in zc.files})
nm = np.load('/tmp/siclink262/so/gw_kept.npz')['name']
C = np.load(f'/tmp/siclink262/so/gwP_{m}.npy').astype('f4')
idx = {c: i for i, c in enumerate(cs)}
par = np.array([idx[str(n).split('-', 1)[1]] for n in nm])
t = np.where(gray[par], 0, np.where(par < 3048, 1, 2))
A = np.linalg.inv(H @ H.T + np.diag(noise**2 / 20)).astype('f4')
XA = C @ A
h = .5 * (XA * C).sum(1)
rare = np.load(R / f'runs/exp262/cloud20/hvP_{m}_0.npy').astype('f4')
ir = (np.load(R / 'runs/exp262/cloud20/plango.npz')['images'] >= 128).mean((1, 2))
i = rng.choice(np.flatnonzero(np.abs(ir - .172) < .015), 300, replace=False)
s = rare[i] + rng.normal(size=(300, M)).astype('f4') @ H.T + rng.normal(size=(300, M)).astype('f4') * noise / 20**.5
print(f'{m}: share of the pictures by parent: training {np.mean(t == 0):.0%}, first 3,048 but not training (Task 1 sort) {np.mean(t == 1):.0%}, 3,049 to 3,500 {np.mean(t == 2):.0%}')
for n, q in (('REAL SHAPES', Q), ('control: light rare characters', s)):
    e = q.astype('f4') @ XA.T - h
    e = np.exp(e - e.max(1, keepdims=True)); e /= e.sum(1, keepdims=True)
    b = e.argmax(1)
    print(f'   {n:32s} belief by parent: ' + ', '.join(f'{k} {e[:, t == j].sum(1).mean():.0%}' for j, k in enumerate(('training', 'Task 1 sort', 'others'))) + ' | best picture: ' + ', '.join(f'{k} {np.mean(t[b] == j):.0%}' for j, k in enumerate(('training', 'Task 1 sort', 'others'))))
# finer: controls matched for ink AND size, from rare characters and from font characters beyond the table; rank of the parent in the table
IM = np.load(R / 'runs/exp262/cloud20/plango.npz')['images']
kind = np.load(T / 'pool.npz')['kind']
IP = np.load(T / 'pool.npz')['images']
box = lambda X: ((X >= 128).any(2).sum(1), (X >= 128).any(1).sum(1), (X >= 128).mean((1, 2)))
def matched(X, lo=44, hi=46.6, n=300):
    a, b, c = box(X)
    j = np.flatnonzero((np.abs((a + b) / 2 - 45.2) < 1.3) & (np.abs(c - .172) < .02))
    return rng.choice(j, n, replace=len(j) < n), len(j)
print('   size of training pictures %.1f x %.1f, ink %.3f; first 3,048 by thirds and the rest: ' % tuple(x.mean() for x in box(IP[:2748])), end='')
lv = np.load(U + 'runs/exp227_cleanroom_t1/level1.npy')
print(', '.join('%.1f x %.1f, %.3f' % tuple(x.mean() for x in box(lv[a:b])) for a, b in ((0, 1000), (1000, 2000), (2000, 3048), (3048, 3500))))
edges = [0, 500, 1000, 1500, 2000, 2500, 3048, 3500]
row = lambda e: ' '.join(f'{e[:, (par >= a) & (par < b)].sum(1).mean() * 100:5.1f}' for a, b in zip(edges, edges[1:]))
print('   belief by rank of the parent, %:            ' + ' '.join(f'{b:5d}' for b in edges[1:]) + '\n   share of the pictures                       ' + ' '.join(f'{np.mean((par >= a) & (par < b)) * 100:5.1f}' for a, b in zip(edges, edges[1:])))
jr, n1 = matched(IM)
fo = np.flatnonzero(kind == 1)
jf, n2 = matched(IP[fo])
s1 = rare[jr] + rng.normal(size=(300, M)).astype('f4') @ H.T + rng.normal(size=(300, M)).astype('f4') * noise / 20**.5
s2 = P[fo[jf]] + rng.normal(size=(300, M)).astype('f4') @ H.T + rng.normal(size=(300, M)).astype('f4') * noise / 20**.5
for n, q in (('REAL SHAPES', Q), (f'rare, same ink and size ({n1})', s1), (f'font characters, same ink and size ({n2})', s2)):
    e = q.astype('f4') @ XA.T - h
    e = np.exp(e - e.max(1, keepdims=True)); e /= e.sum(1, keepdims=True)
    print(f'   {n:43s} ' + row(e))
# which ink reproduces the profile? controls by ink, font characters outside the table and rare ones together, 400 each; number of strokes of the parent
import pickle, os
AX, AP = np.concatenate([IM, IP[fo]]), np.concatenate([rare, P[fo]])
a_, b_, c_ = box(AX)
def prof(q):
    e = q.astype('f4') @ XA.T - h
    e = np.exp(e - e.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
print('   controls by ink (all sizes):')
for lo, hi in ((.10, .13), (.13, .145), (.145, .16), (.16, .175), (.175, .19), (.19, .21)):
    j = rng.choice(np.flatnonzero((c_ >= lo) & (c_ < hi)), 400)
    q = AP[j] + rng.normal(size=(400, M)).astype('f4') @ H.T + rng.normal(size=(400, M)).astype('f4') * noise / 20**.5
    print(f'   ink {lo:.3f} to {hi:.3f}, box {a_[j].mean():.1f} x {b_[j].mean():.1f}                  ' + row(prof(q)))
