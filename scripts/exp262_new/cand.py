"""EXP262: are the new Task 4 shapes among the rare two-part characters that the hosts' own Task 1 rule gives? The list was made on December 15 for Task 1 (EXP227 pool.py, no Task 4 data existed then):
font characters outside the first 3,048 of the Level-1 table whose two parts (beside or above each other) are both among the 300 table characters kept out of training. 1,414 such characters; the hosts used 40 in Task 1.
The other 1,374 were left out of every Task 4 practice set so far (the practice set took the REST of the font). Here: their predicted responses (rented machine, training data only) against the responses of the real shapes.
Yardsticks: check characters (should not pick them), and shapes simulated from the list by the model (how it looks when the truth IS in the list).
A DIAGNOSIS on this computer; nothing is fitted to the test recordings.      usage: cand.py mouse cloud_dir"""
import sys
import time
import numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp260_task4'))
from dec import T, data
t0, m, CL = time.time(), sys.argv[1], Path(sys.argv[2])
rng = np.random.default_rng(4)
z = np.load('/tmp/siclink262/cand.npz')
chars, t1, cimg = z['chars'], z['t1'], z['images']
typ = np.where(np.arange(len(chars)) < 300, 0, np.where(t1, 1, 2))            # 0 the 300 of the table (all shown in Task 1), 1 the 40 rare ones of Task 1, 2 new rare two-part characters
d = data(m, 6, '_famb', 300, .5, None, 'oofu')
P, Y, noise, H, held, Q = d['P'], d['Y'], d['noise'], d['H'], d['held'], d['Q']
C = np.load(CL / f'hvP_{m}_0.npy').astype('f4')
K0 = np.load(CL / f'hvK_{m}.npy')
print(f'{m}: {len(C)} candidates ({np.bincount(typ).tolist()}: the 300, the 40, new rare); training characters predicted on the rented machine differ from this computer by {np.abs(K0 - P[:2748]).mean():.4f} (spread {P[:2748].std():.2f})', flush=True)
kind = np.load(T / 'pool.npz')['kind']
ALL = np.concatenate([P, C])
new = np.flatnonzero(typ == 2) + len(P)


def run(name, q, K, drop=None, truth=None):
    A = np.linalg.inv(H @ H.T + np.diag(noise**2 / K))
    PA = ALL @ A
    h = .5 * (PA * ALL).sum(1)
    out = dict(best=[], lead=[], mass=[], bc=[], pmax=[], rank=[])
    for i in range(0, len(q), 64):
        e = q[i:i + 64] @ PA.T - h
        if drop is not None:
            e[np.arange(len(e)), drop[i:i + 64]] = -1e9
        bp, bc = e[:, :len(P)].max(1), e[:, new].max(1)
        w = np.exp(e - e.max(1, keepdims=True))
        out['best'].append(e.argmax(1)); out['lead'].append(bc - bp); out['mass'].append(w[:, new].sum(1) / w.sum(1)); out['bc'].append(new[e[:, new].argmax(1)]); out['pmax'].append(1 / w.sum(1))
        if truth is not None:
            out['rank'].append((e > e[np.arange(len(e)), truth[i:i + 64]][:, None]).sum(1))
    o = {k: np.concatenate(v) for k, v in out.items() if v}
    isn = o['best'] >= len(P)
    tb = typ[np.clip(o['best'] - len(P), 0, None)]
    s = (f'   {name:62s} best image of all is a new rare two-part character for {np.mean(isn & (tb == 2)):6.1%} (one of the 300: {np.mean(isn & (tb == 0)):.1%}, of the 40: {np.mean(isn & (tb == 1)):.1%}) | '
         f'best new one against the best practice image, nats: mean {o["lead"].mean():+.2f}, above 0 / 5 / 15: {np.mean(o["lead"] > 0):.0%} / {np.mean(o["lead"] > 5):.0%} / {np.mean(o["lead"] > 15):.0%} | belief on the new ones {o["mass"].mean():.3f} | '
         f'probability of the best image {o["pmax"].mean():.3f}')
    if truth is not None:
        s += f' | TRUE image first {np.mean(o["rank"] == 0):.1%}, among the first 5 {np.mean(o["rank"] < 5):.1%}'
    print(s, flush=True)
    return o


print(f'   share of the new rare characters among all {len(ALL)} images: {len(new) / len(ALL):.3f}', flush=True)
run('check characters, 5 repeats (own image in the set)', Y[held], 5)
f = np.load(T / f'f_{m}_6.npz')
Z = (f['te'].astype('f4').reshape(-1, f['te'].shape[2]) @ d['lin']).reshape(300, 20, -1) + d['off']
run('real shapes, 5 of their 20 repeats', np.stack([Z[i, rng.choice(20, 5, replace=False)].mean(0) for i in range(300)]), 5)
o = run('real shapes, all 20 repeats', Q, 20)
M = P.shape[1]
for K in (5, 20):
    pick = rng.choice(new, 300, replace=False)
    sim = ALL[pick] + rng.normal(size=(300, M)).astype('f4') @ H.T + rng.normal(size=(300, M)).astype('f4') * noise / K**.5
    run(f'yardstick: 300 new rare characters simulated by the model, {K} repeats', sim, K, truth=pick)
fo = rng.choice(np.flatnonzero(kind == 1), 300, replace=False)
sim = P[fo] + rng.normal(size=(300, M)).astype('f4') @ H.T + rng.normal(size=(300, M)).astype('f4') * noise / 20**.5
run('yardstick: 300 OTHER font characters simulated, 20 repeats', sim, 20, truth=fo)
isn = o['best'] >= len(P)
bc = o['bc'] - len(P)
order = np.argsort(-o['lead'])
print(f'   real shapes, 20 repeats: different best new characters among the 300 shapes: {len(set(bc.tolist()))}; among the {int((o["lead"] > 0).sum())} shapes where a new one is ahead: {len(set(bc[o["lead"] > 0].tolist()))}', flush=True)
print('   the 60 shapes with the largest lead of a new rare character: ' + ' '.join(f'{chars[bc[i]]}{o["lead"][i]:+.0f}' for i in order[:60]), flush=True)
np.savez(f'/tmp/siclink262/cand_{m}.npz', lead=o['lead'], bc=bc, best=o['best'], mass=o['mass'], pmax=o['pmax'])
print(f'   {time.time() - t0:.0f}s')
