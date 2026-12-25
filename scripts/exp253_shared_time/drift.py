"""EXP253: does slow brain-state drift place a trial in time, consistently across recordings?

The presentation sequence is shared by all recordings, so a glyph's four training trials occur at the same four times in each.
Any drift with a common time course makes glyph means of the 0-35 ms window (before the glyph's own response) agree across
recordings along a few strong directions. Canonical directions are fit on half the glyphs and scored on the other half.
"""
import json, sys, numpy as np, time
from pathlib import Path
D = Path(__file__).resolve().parents[3] / 'Untitled/data/official_dataset'; N = 2748
OUT = Path(__file__).resolve().parents[2] / 'runs/exp253_shared_time'; OUT.mkdir(exist_ok=True)
cat = json.loads((D / 'catalog.json').read_text())
def load(m, s, split='train', task=None):
    b = [b for b in cat['blocks'] if b['split'] == split and b['mouse'] == m and b['session'] == s and (task is None or b['task'] == task)][0]
    with np.load(D / b['path']) as z: return {k: z[k] for k in z.files}, b['n_units']
def counts(d, U, edges):
    n = len(d['trial_ptr']) - 1; tr = np.repeat(np.arange(n), np.diff(d['trial_ptr'])); t = d['spike_samples'] / 30.
    b = np.searchsorted(edges, t, side='right') - 1; ok = (b >= 0) & (b < len(edges) - 1); B = len(edges) - 1
    return np.bincount((tr[ok] * U + d['unit_index'][ok]) * B + b[ok], minlength=n * U * B).reshape(n, U, B).astype('f4')
if __name__ == '__main__':
    X = {}
    for m in ('mice1', 'mice2'):
        for s in range(1, 5):
            d, U = load(m, f'session{s}'); c = np.sqrt(counts(d, U, [0, 35.]) + .375)[:, :, 0]
            o = np.argsort(d['target'], kind='stable').reshape(N, 4); X[m, s] = c[o]
            if s == 1: print(m, sorted(d), 'targets in file order', d['target'][:12], flush=True)
    keys = list(X); g = np.random.default_rng(0)
    def wh(c):          # noise-whitened top 40 directions of single-trial pre-stimulus activity
        z = c.reshape(-1, c.shape[2]); z = z - z.mean(0); e, v = np.linalg.eigh(z.T @ z / len(z)); return (c - c.mean((0, 1))) @ v[:, -40:] / np.sqrt(e[-40:]), e[::-1] / e.sum()
    W = {k: wh(v) for k, v in X.items()}
    print('variance in top state directions', {f'{k[0]}s{k[1]}': (w[1][:3]).round(3).tolist() for k, w in W.items()})
    Mn = {k: w[0].mean(1) * 2 for k, w in W.items()}      # unit variance if trials are independent
    def cca(a, b, reps=6):
        out = []
        for r in range(reps):
            p = np.random.default_rng(r).permutation(N); i, j = p[:N//2], p[N//2:]
            u, _, vt = np.linalg.svd(a[i].T @ b[i] / len(i)); out.append([np.corrcoef(a[j] @ u[:, q], b[j] @ vt[q])[0, 1] for q in range(3)])
        return np.mean(out, 0)
    real, null = [], []
    for x in range(8):
        for y in range(x + 1, 8):
            a, b = Mn[keys[x]], Mn[keys[y]]; real.append(cca(a, b)); null.append(cca(a, b[g.permutation(N)]))
    real, null = np.array(real), np.array(null); same = np.array([keys[x][0] == keys[y][0] for x in range(8) for y in range(x + 1, 8)])
    print('held-out canonical r (top 3): same mouse', real[same].mean(0).round(4), 'cross mouse', real[~same].mean(0).round(4), 'shuffled', null.mean(0).round(4), '+-', null.std(0).round(4))
