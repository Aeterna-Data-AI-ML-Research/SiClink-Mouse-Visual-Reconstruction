"""EXP255: does each of the 40 inferred Task 1 characters fit the recordings better than every other candidate?

A character's 160 test trials (8 recordings x 20, grouped by the v10 answers) are averaged per recording and compared with the
CrossMouse encoder's prediction for 1,714 rendered characters (300 known unseen characters + 1,414 two-part candidates, EXP227).
Per-feature gain, offset and error variance come from the 300 known characters only (5-fold, so they are an honest control).
"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B, v10_encoder as E
from nc import DATA, DEV, N, OUT as X2
from cross import packs
OUT = R / 'runs/exp255_t1_gallery'; M = ('mice1', 'mice2'); P227 = R.parent / 'Untitled/runs/exp227_cleanroom_t1'


def pool():
    d = json.loads((P227 / 'pool.json').read_text()); im = np.load(P227 / 'first.npy'); ch = d['sure'] + d['rare']; assert len(ch) == len(im); return ch, im


def features(seeds=(0,), tag=''):
    f = OUT / f"pred_{'-'.join(map(str, seeds))}{tag}.npz"
    if f.exists(): return dict(np.load(f))
    ch, im = pool(); raw = im.astype('f4')[:, None] / 255; fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV); ms, sh = [], []
    for s in seeds:
        ck = torch.load(X2 / f'cross_sd{s}{tag}.pt', weights_only=False); q = E.V6CrossMouseModel(ck['specs'], in_ch=fe.out_ch, use_sp_resid=True).to(DEV); q.load_state_dict(ck['state']); q.eval(); ms.append(q); sh.append(ck['shifts'])
    out = {}
    with torch.no_grad():
        for m in M: out[m] = np.stack([E.predict_v6_tta(ms, m, raw, fe, 0., 0., sess_idx=s, per_model_shifts=[tuple(map(float, x[m][s])) for x in sh], tta=True, device=DEV) for s in range(4)])
    np.savez(f, **out); return out


def trials(m):
    """[4, 340 samples, 20, D] Task 1 trials in the encoder's own normalisation, in catalogue order"""
    f = OUT / f'trials_{m}.npz'
    if f.exists(): return np.load(f)['x']
    cat = json.loads((DATA / 'catalog.json').read_text())['blocks']; X = []
    for j in range(1, 5):
        g = lambda k, v: [b for b in cat if b['mouse'] == m and b['session'] == f'session{j}' and b.get(k) == v][0]; b = g('split', 'train'); U = b['n_units']
        with np.load(DATA / b['path']) as z: d = {k: z[k] for k in z.files}
        with np.load(DATA / g('task', 'task1')['path']) as z: t = {k: z[k] for k in z.files}
        o = np.argsort(d['target'], kind='stable').reshape(N, 4)[:, :3]; ev, pre = B.extract_trial_features(d, U, 'rc12', 'pow75'); e1, p1 = B.extract_trial_features(t, U, 'rc12', 'pow75')
        X.append(B.preprocess_train_and_test_same_session(ev[o], pre[o], e1.reshape(340, 20, *e1.shape[1:]), p1.reshape(340, 20, *p1.shape[1:]))[1].reshape(340, 20, -1))
    x = np.stack(X).astype('f4'); np.savez(f, x=x); return x


def main():
    t0 = time.time(); ch, im = pool(); pred = features(); v = np.load(X2 / 'v10_t1t2.npz'); key = {(p >= 128).tobytes(): i for i, p in reversed(list(enumerate(im)))}; tot, per = 0, {}
    lab = {(m, s): np.array([key.get((x >= 128).tobytes(), -1) for x in v[f'task1_{m}_session{s+1}']]) for m in M for s in range(4)}; miss = sum((x < 0).sum() for x in lab.values()); print('v10 images not in the pool', miss, 'of 2720')
    gal = np.unique(np.concatenate(list(lab.values()))); gal = gal[gal >= 0]; known = gal[gal < 300]; new = gal[gal >= 300]; print('gallery', len(gal), 'known', len(known), 'inferred', len(new))
    fold = np.random.default_rng(0).integers(0, 5, len(known))
    for m in M:
        x = trials(m); D = x.shape[-1]; pk = np.load(X2 / f'cross_data_{m}.npz'); L = 0
        for s in range(4):
            y = np.stack([x[s][lab[m, s] == g].reshape(-1, D).mean(0) if (lab[m, s] == g).any() else np.full(D, np.nan) for g in gal]); r = (x[s] - x[s].mean(1, keepdims=True)).reshape(-1, D); C = r.T @ r / (340 * 19); C = .6 * C + .4 * np.diag(np.diag(C)); ev, V = np.linalg.eigh(C); W = V / np.sqrt(ev)        # noise-whitened axes
            y, q = (y - np.nanmean(y, 0)) @ W, pred[m][s] @ W; q = q - q[known].mean(0); l = np.full((len(gal), len(ch)), np.nan)
            for k in range(6):                                                # k < 5: known characters scored by a fit that excludes them; 5: inferred characters
                tr = np.flatnonzero(gal < 300)[fold != k]; te = np.flatnonzero(gal < 300)[fold == k] if k < 5 else np.flatnonzero(gal >= 300); ok = np.isfinite(y[tr, 0]); a, b = q[gal[tr[ok]]], y[tr[ok]]
                g = ((a - a.mean(0)) * (b - b.mean(0))).mean(0) / (a.var(0) + 1e-3); g = np.clip(g, 0, 3); c = b.mean(0) - g * a.mean(0); e = ((b - c - g * a)**2).mean(0) + .01; z = (y[te] - c) / np.sqrt(e); p = q * g / np.sqrt(e); l[te] = -.5 * ((z**2).sum(1)[:, None] + (p**2).sum(1)[None] - 2 * z @ p.T)
            L = L + np.nan_to_num(l)
        per[m] = L; tot = tot + L
    kn = np.flatnonzero(gal < 300); nw = np.flatnonzero(gal >= 300); rk = lambda l, i: (l[i] > l[i, gal[i]][:, None]).sum(1)
    for n, l in (*per.items(), ('both', tot)):
        a, b = rk(l, kn), rk(l, nw); print(f'{n}: known characters ranked first {np.mean(a == 0):.3f}, in top 5 {np.mean(a < 5):.3f} | inferred ranked first {np.mean(b == 0):.3f}, top 5 {np.mean(b < 5):.3f}')
    T = float(np.std(tot[kn] - tot[kn].mean(1, keepdims=True))); print('inferred characters not ranked first (mouse ranks, best alternatives with log-likelihood lead over the v10 choice):')
    for i in nw:
        o = np.argsort(-tot[i])[:3]
        if o[0] != gal[i]: print('  ', ch[gal[i]], 'ranks m1', rk(per['mice1'], [i])[0], 'm2', rk(per['mice2'], [i])[0], 'both', rk(tot, [i])[0], '|', [(ch[j], round(float(tot[i, j] - tot[i, gal[i]]), 1), 'in gallery' if j in gal else '') for j in o])
    np.savez(OUT / 'audit.npz', gal=gal, tot=tot, m1=per['mice1'], m2=per['mice2'], chars=np.array(ch)); print(round(time.time() - t0), 's')


if __name__ == '__main__': main()
