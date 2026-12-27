"""EXP262: the proportions of the frame shapes, measured on the real shapes with a certain frame (slotnames.py): inner part at width x height x place on a grid, hosts' font / one stroke width, proportions kept or squeezed. Real predictions, no additive rule.
A program with a fixed box would show the SAME best box for all shapes.   step 1: geomfit.py make dump.txt [procs]  -> poolgf.npz;  fastpred.py poolgf _gf ...;  step 2: geomfit.py read
A DIAGNOSIS on this computer, nothing is fed back."""
import sys, time
import numpy as np
from multiprocessing import get_context
from pathlib import Path
D = Path('/tmp/siclink262'); T = '/tmp/siclink260/'
SX = (.3, .4, .5, .6, .7); SY = (.3, .4, .5, .6, .7, .8)
# free area of each frame: the inner box lies in it at left/middle/right and top/middle/bottom
AREA = {'囗': (.1, .1, .9, .92), '门': (.14, .24, .86, 1), '冂': (.1, .12, .9, 1), '厂': (.2, .14, 1, 1), '广': (.2, .22, 1, 1), '尸': (.2, .34, 1, 1), '勹': (0, .3, .8, 1), '匚': (.12, .1, 1, .88), '凵': (.12, 0, .88, .86)}
def shapes(m):
    import slotdiag as s
    q, K, parts, FR = s.q, s.K, s.parts, s.FR; y = q * s.W - s.c0; n = len(y); fr = [g for g in s.grp if g[1] == 2]; ot = [g for g in s.grp if g[1] < 2]
    E = np.stack([(y @ s.SA[p] - .5 * (s.SA[p]**2).sum())[:, None] + y @ s.SB[r:r + K].T - .5 * (s.SB[r:r + K]**2).sum(1) - s.SA[p] @ s.SB[r:r + K].T for a, l, i, j, p, r in fr], 1)      # shapes, frame groups, parts
    z = np.load(D / f'slot_{m}.npz'); o = z['be'][:, [g[1] < 2 for g in s.grp]].max(1); lead = E.max((1, 2)) - o; out = []
    for i in np.argsort(-lead):
        if lead[i] < .5 or len(out) >= 16: break
        e = np.logaddexp(E[i, :len(FR)], E[i, len(FR):]); k = np.argsort(-e.ravel())[:60]; c = [(FR[a // K], parts[a % K]) for a in k if FR[a // K] in AREA][:5]; out.append((int(i), c))
    return out
def work(a):
    import slots, gwiki; from programs2 import HOST; from PIL import ImageFont
    f, c, sk = a; fonts = {'font': ImageFont.truetype(HOST, 1600)}; x0, y0, x1, y1 = AREA[f]; o, me = [], []
    for d in ('font', 'skel'):
        base = slots.raw(d, [f], [(0, 0, 1, 1)], sk, fonts)
        for sx in SX:
            for sy in SY:
                if sx > x1 - x0 + .02 or sy > y1 - y0 + .02: continue
                for ax in (.5, 1.) if f in '厂广尸' else (.5,):
                    for ay in (.5, 1.) if f in '厂广尸勹门冂' else (.5,):
                        a0, b0 = x0 + ax * (x1 - x0 - sx), y0 + ay * (y1 - y0 - sy); b = (max(a0, 0), max(b0, 0), min(a0 + sx, 1), min(b0 + sy, 1)); o.append(slots.canvas(np.maximum(base, slots.raw(d, [c], [b], sk, fonts)))); me.append((d == 'skel', sx, sy, ax, ay))
    return f, c, np.stack(o), me
if __name__ == '__main__':
    if sys.argv[1] == 'make':
        import gwiki, programs2 as p2; t0 = time.time(); S = {}
        for m in ('mice1', 'mice2'): sys.argv = ['x', m]; sys.modules.pop('slotdiag', None); S[m] = shapes(m)
        G = gwiki.load('../../runs/exp262/fonts_download/glyphwiki/dump_newest_only.txt'); gwiki.G.update(G); jobs = sorted({x for v in S.values() for _, c in v for x in c}); sk = p2.skeletons(G, {y for x in jobs for y in x}); print(S, len(jobs), 'pairs', flush=True)
        with get_context('spawn').Pool(4) as pool: r = pool.map(work, [(f, c, sk) for f, c in jobs if f in sk and c in sk], chunksize=2)
        X = np.concatenate([x[2] for x in r]); ji = np.concatenate([np.full(len(x[2]), k) for k, x in enumerate(r)]); me = np.concatenate([np.array(x[3], 'f4') for x in r]); tr = np.load(D / 'up_e/train2748.npz'); tr = tr[tr.files[0]]
        np.savez(T + 'poolgf.npz', images=np.concatenate([tr, X]), ji=ji, me=me, pairs=np.array([x[0] + x[1] for x in r]), shapes=np.array(repr(S))); print(len(X), f'pictures | {time.time() - t0:.0f}s')
    else:
        from diag import load; z = np.load(T + 'poolgf.npz'); S = eval(str(z['shapes'])); ji, me, pairs = z['ji'], z['me'], [str(x) for x in z['pairs']]
        for m in S:
            d = load(m); u = np.load(D / f'up_e/lin_{m}.npz'); P = (np.load(T + f'e_{m}_6_gf.npz')['pred'][2748:].astype('f4') @ u['lin'] + u['off']) @ d['L']; g = np.c_[me[:, 0], me[:, 1], me[:, 2]]; tot = np.zeros((2, len(SX), len(SY))); print(m)
            for i, c in S[m]:
                j = np.flatnonzero(np.isin(ji, [pairs.index(a + b) for a, b in c if a + b in pairs])); y = d['q'][i]; e = P[j] @ y - .5 * (P[j]**2).sum(1); mis = ((y**2).sum() - 2 * e.max()) / 300; o = np.argsort(-e)[:1]; w = np.exp((e - e.max()) / 1.5); w /= w.sum()
                full = d['P'][:0]; k = j[o[0]]; print(f'   #{i:3d} best {pairs[ji[k]]} {"skel" if me[k, 0] else "font"} width {me[k, 1]:.1f} height {me[k, 2]:.1f} place {me[k, 3]:.1f} {me[k, 4]:.1f} | misfit {mis:.2f} | belief: skel {w @ me[j, 0]:.2f}, width {w @ me[j, 1]:.2f}, height {w @ me[j, 2]:.2f}, place {w @ me[j, 3]:.2f} {w @ me[j, 4]:.2f}')
                for a in range(2):
                    for b, sx in enumerate(SX):
                        for h, sy in enumerate(SY): q = (me[j, 0] == a) & np.isclose(me[j, 1], sx) & np.isclose(me[j, 2], sy); tot[a, b, h] += w[q].sum()
            print('   sum of the beliefs, rows width .3 to .7, columns height .3 to .8, font | skel'); [print('     ', ' '.join(f'{v:4.1f}' for v in tot[0, b]), ' | ', ' '.join(f'{v:4.1f}' for v in tot[1, b])) for b in range(len(SX))]
