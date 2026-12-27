"""EXP262: do the made-up pairs of the hosts' 22 simple parts (synth.py) explain the real Task 4 shapes? Per drawing variant: how often the best image of all is such a pair, its lead over the best practice image,
against check characters (control) and shapes simulated from the variant by the model (how it looks when the truth IS there). Then, for the best variant: which pairs are picked, whether they are the pairs that do NOT
exist as characters, how evenly the parts are used. A DIAGNOSIS on this computer; nothing is fitted to the test recordings.      usage: synth2.py mouse cloud_dir [file number]"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m, CL = time.time(), sys.argv[1], Path(sys.argv[2])
k = sys.argv[3] if len(sys.argv) > 3 else '1'
rng = np.random.default_rng(4)
z = np.load('/tmp/siclink262/synth.npz')
var, op, pa, pb, ex = z['variant'], z['op'], z['a'], z['b'], z['exists']
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
C = np.load(CL / f'hvP_{m}_{k}.npy').astype('f4')
assert len(C) == len(var), (len(C), len(var))
M = P.shape[1]
NAMES = ['squeezed one way, small gap', 'squeezed one way, larger gap', 'both parts at half size, small gap', 'both parts at half size, larger gap', 'squeezed one way, usual stroke width', 'wider stock, squeezed one way']


def ev(q, K, X):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K))
    XA = X @ A
    return q @ XA.T - .5 * (XA * X).sum(1)


eP = {('check', 5): ev(Y[held], 5, P), ('real', 20): ev(Q, 20, P)}
print(f'{m}: {len(C)} made-up pairs in {len(set(var.tolist()))} variants | {time.time() - t0:.0f}s', flush=True)
keep = {}
for v in range(6):
    s = np.flatnonzero(var == v)
    line = f'   {NAMES[v]:38s} ({len(s):5d} images)'
    for name, q, K in (('check', Y[held], 5), ('real', Q, 20)):
        e = ev(q, K, C[s])
        lead = e.max(1) - eP[(name, K)].max(1)
        mass = np.exp(e - np.maximum(e.max(1), eP[(name, K)].max(1))[:, None]).sum(1)
        mass = mass / (mass + np.exp(eP[(name, K)] - np.maximum(e.max(1), eP[(name, K)].max(1))[:, None]).sum(1))
        line += f' | {name}: a pair is the best image of all for {np.mean(lead > 0):5.1%}, lead {lead.mean():+6.2f} (above 5 / 15: {np.mean(lead > 5):.0%} / {np.mean(lead > 15):.0%}), belief {mass.mean():.3f}'
        if name == 'real':
            keep[v] = (e, lead)
    pick = rng.choice(s[ex[s] == ''], 300, replace=False) if np.sum(ex[s] == '') >= 300 else rng.choice(s, 300, replace=False)
    sim = C[pick] + rng.normal(size=(300, M)).astype('f4') @ H.T + rng.normal(size=(300, M)).astype('f4') * noise / 20**.5
    e, ep = ev(sim, 20, C[s]), ev(sim, 20, P)
    first = e.argmax(1) == np.searchsorted(s, pick)
    lead = e.max(1) - ep.max(1)
    line += f' | simulated from it, 20 repeats: best of all {np.mean(lead > 0):5.1%}, lead {lead.mean():+6.2f} (above 5 / 15: {np.mean(lead > 5):.0%} / {np.mean(lead > 15):.0%}), true pair first among the pairs {first.mean():.0%}'
    print(line, flush=True)
bv = max(range(5), key=lambda v: keep[v][1].mean())
e, lead = keep[bv]
s = np.flatnonzero(var == bv)
b = s[e.argmax(1)]
ahead = lead > 0
print(f'   best variant: {NAMES[bv]}. Picked pairs: {len(set(b.tolist()))} different among 300 shapes; pairs that do NOT exist as a character: {np.mean(ex[b] == ""):.1%} of the picks (of all pairs {np.mean(ex[s] == ""):.1%}); '
      f'among the {int(ahead.sum())} shapes where a pair is ahead: {np.mean(ex[b[ahead]] == ""):.1%}; beside {np.mean(op[b] == 0):.0%}, above {np.mean(op[b] == 1):.0%}', flush=True)
for nm, arr in (('first part', pa[b]), ('second part', pb[b])):
    u, c = np.unique(arr, return_counts=True)
    o = np.argsort(-c)
    print(f'      {nm}: ' + ' '.join(f'{u[i]}{c[i]}' for i in o), flush=True)
o = np.argsort(-lead)
print('   the 50 clearest: ' + ' '.join(f'{"⿰⿱"[op[b[i]]]}{pa[b[i]]}{pb[b[i]]}{lead[i]:+.0f}' for i in o[:50]), flush=True)
np.savez(f'/tmp/siclink262/synth2_{m}.npz', lead=np.stack([keep[v][1] for v in range(6)]), best=b, bv=bv)
print(f'   {time.time() - t0:.0f}s')
