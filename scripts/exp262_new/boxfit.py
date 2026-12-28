"""EXP262: closed boxes only: 囗 with every simple part inside (radicals up to 6 strokes, table characters up to 5 strokes), 4 widths x 5 heights, hosts' font, real predictions. Which part, which size, and is the size a rule?
step 1: boxfit.py make -> poolbf.npz; fastpred.py poolbf _bf ...; step 2: boxfit.py read      A DIAGNOSIS on this computer, nothing is fed back."""
import sys, time
import numpy as np
from multiprocessing import get_context
from pathlib import Path
D = Path('/tmp/siclink262'); T = '/tmp/siclink260/'; SX, SY = (.46, .53, .6, .67), (.42, .49, .56, .63, .7)
def work(cs):
    import slots; from programs2 import HOST, BOLD; from PIL import ImageFont
    fo = {'font': ImageFont.truetype(HOST, 1600), 'bold': ImageFont.truetype(BOLD, 1600)}; base = slots.raw('font', ['国'], [(0, 0, 1, 1)], None, fo); from scipy import ndimage as nd
    l, n = nd.label(base > 100); M = nd.binary_dilation(l == l[tuple(np.argwhere(base > 100)[0])], iterations=2); base = np.where(M, base, 0).astype('u1')          # the frame as the designer drew it inside a character
    ys, xs = np.nonzero(base[60:-60, 60:-60] > 100); o = []
    for c in cs:
        for sx in SX:
            for sy in SY: b = (.5 - sx / 2, .485 - sy / 2, .5 + sx / 2, .485 + sy / 2); o.append(slots.canvas(np.maximum(base, slots.raw('font', [c], [b], None, fo))))
    return np.stack(o)
if __name__ == '__main__':
    if sys.argv[1] == 'make':
        from programs2 import KX, U; t0 = time.time(); cs = open(U + '.cache_tmp/bowen_calibrated/characters.txt', encoding='utf8').read().splitlines(); P = list(dict.fromkeys(cs[:400] + list(''.join(KX[k] for k in range(1, 7)))))
        with get_context('spawn').Pool(4) as pool: X = np.concatenate(pool.map(work, [P[i:i + 20] for i in range(0, len(P), 20)], chunksize=1))
        tr = np.load(D / 'up_e/train2748.npz'); tr = tr[tr.files[0]]; np.savez(T + 'poolbf.npz', images=np.concatenate([tr, X]), parts=np.array(P)); print(len(P), 'parts', len(X), f'pictures | {time.time() - t0:.0f}s')
        from PIL import Image; Image.fromarray(np.concatenate([np.concatenate(list(X[20 * i:20 * i + 20]), 1) for i in range(8)])).save('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/boxfit.png')
    else:
        from diag import load; z = np.load(T + 'poolbf.npz'); parts = [str(x) for x in z['parts']]; K = len(parts); rng = np.random.default_rng(0)
        for m, S in (('mice1', [2, 6, 11, 24, 39, 57, 81, 89, 95, 101, 138, 141, 153, 199, 215, 234, 241, 254, 262]), ('mice2', [1, 16, 23, 58, 67, 84, 110, 128, 147, 154, 156, 211, 219])):
            d = load(m); u = np.load(D / f'up_e/lin_{m}.npz'); P = (np.load(T + f'e_{m}_6_bf.npz')['pred'][2748:].astype('f4') @ u['lin'] + u['off']) @ d['L']; B = np.asarray(d['P'][np.flatnonzero(np.load(D / f'layout_{m}.npz')['lay'] == 1)])
            def show(name, y, truth=None):
                e = P @ y - .5 * (P**2).sum(1); eb = (B @ y - .5 * (B**2).sum(1)).max(); w = np.exp(e - e.max()); w /= w.sum(); w = w.reshape(K, len(SX), len(SY)); pc = w.sum((1, 2)); o = np.argsort(-pc)[:4]; sz = w.sum(0)
                return pc.max(), ((y**2).sum() - 2 * e.max()) / 300, e.max() - eb, f'   {name:22s} misfit {((y**2).sum() - 2 * e.max()) / 300:.2f}, against the best other box {e.max() - eb:+5.1f} | ' + ' '.join(f'{parts[k]}{100 * pc[k]:.0f}' for k in o) + f' | width {(sz.sum(1) * SX).sum():.2f} height {(sz.sum(0) * SY).sum():.2f}', sz
            tot = 0; r = []; print(m)
            for i in S: a = show(f'#{i}', d['q'][i]); print(a[3]); tot = tot + a[4]; r.append(a[:3])
            i = rng.choice(len(P), 200); s = [show('', P[k] + rng.normal(size=300).astype('f4')) for k in i]; f = lambda v: f'part known (>80%) {np.mean([x[0] > .8 for x in v]):.0%}, misfit {np.median([x[1] for x in v]):.2f}, against the best other box {np.median([x[2] for x in v]):+.1f}'
            print('   REAL:', f(r), '| simulated from this list:', f(s)); print('   sizes (rows width, columns height), sum of the beliefs:\n' + '\n'.join('      ' + ' '.join(f'{v:4.1f}' for v in x) for x in tot))
