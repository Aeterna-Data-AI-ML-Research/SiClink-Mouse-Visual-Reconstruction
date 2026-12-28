"""EXP262: NEW characters put together from parts with the proportions a type designer gives them: GlyphWiki stores the squeezed forms of a part by position (-01 left, -02 right, -03 top, -04 bottom, -05 frame, -06/-07 inside).
Every common first part (60 left, 40 top, 30 frame) with every used second part of the matching position; most of the results exist in no dictionary. Drawn by gwiki.py; left out: over 18 strokes, parts that hardly fit (strokes of the two on top of each other).
Unlike halves.py, synth.py and compound.py, which cut or scaled whole characters.      usage: gwpairs.py dump.txt procs out.npz [seed=0]"""
import collections
import re
import sys
import time
import numpy as np
from multiprocessing import Pool
import gwiki

if __name__ == '__main__':
    t0 = time.time()
    G = gwiki.load(sys.argv[1])
    use = collections.Counter()
    for n, d in G.items():
        if re.fullmatch(r'u[0-9a-f]{4,5}(-[gjtk]v?)?', n):
            for s in d.split('$'):
                f = s.split(':')
                if f[0] == '99' and len(f) > 7:
                    r = re.fullmatch(r'(u[0-9a-f]{4,5}-(\d\d))(-.*)?', f[7].split('@')[0])
                    if r and r[1] in G:
                        use[(r[2], r[1])] += 1
    top = lambda k, m, lo=1: [b for (a, b), u in use.most_common() if a in k and u >= lo][:m]
    gwiki.G.update(G)
    ns = lambda n: len(gwiki.strokes(G[n]))
    A = {'lr': (top(('01',), 60), top(('02',), 900, 2)), 'tb': (top(('03',), 40), top(('04',), 340, 1)), 'in': (top(('05',), 30), top(('06', '07'), 200, 2))}
    names, sort = [], []
    for k, (a, b) in A.items():
        sa, sb = {x: ns(x) for x in a}, {x: ns(x) for x in b}
        for x in a:
            for y in b:
                if x.split('-')[0] != y.split('-')[0] and 3 <= sa[x] + sb[y] <= 18:
                    n = f'new-{k}-{x}+{y}'
                    G[n] = f'99:0:0:0:0:200:200:{x}$99:0:0:0:0:200:200:{y}'
                    names.append(n); sort.append(k)
    gwiki.G.update(G)
    print({k: (len(a), len(b)) for k, (a, b) in A.items()}, len(names), 'combinations', flush=True)
    with Pool(int(sys.argv[2])) as pool:                                     # started after G was filled: the workers inherit it
        R = pool.map(gwiki.one, [(n, 13.2, .2, .94) for n in names], chunksize=200)
    seen, X, N, K = set(), [], [], []
    for n, k, b in zip(names, sort, R):
        if b is not None and b not in seen:
            seen.add(b); X.append(np.frombuffer(b, 'u1').reshape(64, 64)); N.append(n); K.append(k)
    X = np.stack(X)
    np.savez(sys.argv[3], images=X, name=np.array(N), sort=np.array(K))
    print(f'{len(X)} pictures, ink {np.mean(X >= 128):.3f}, {time.time() - t0:.0f} s', flush=True)
