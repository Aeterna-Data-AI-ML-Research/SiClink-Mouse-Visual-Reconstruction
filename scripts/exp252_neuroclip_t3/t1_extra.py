"""EXP252: Task 1 test trials as extra NeuroCLIP training classes, labelled by scripts/exp254_t1_cross_session/self_label.py.

Those labels come from our own EXP243 answers refined by cross-session templates, not from the v10 predictions. TRANSDUCTIVE:
it uses unlabelled Task 1 test recordings. Task 3 queries (held-out repeat 3 or the Task 3 test trials) are never touched.
"""
import json
import numpy as np
from scipy.ndimage import gaussian_filter
import v10_blocks as B
from nc import DATA, N, OUT, REPO, pictures, utility
from fuse4 import blur_unit


def extra(mouse, transform, full):
    p = OUT / f"t1x_{mouse}_{transform}{'_full' if full else ''}.npz"
    if p.exists(): return dict(np.load(p))
    q = np.load(REPO / f'runs/exp254_t1_cross_session/self_{mouse}.npz'); lab = q['labels']; img = q['gallery'].reshape(340, 64, 64).astype('f4') / 255; cat = json.loads((DATA / 'catalog.json').read_text())['blocks']; X, A, Ytr = [], [], []
    get = lambda s, k, v: [b for b in cat if b['mouse'] == mouse and b['session'] == s and b.get(k) == v][0]; R = 4 if full else 3
    for j in range(4):
        s = f'session{j+1}'; b = get(s, 'split', 'train')
        with np.load(DATA / b['path']) as z: d = {k: z[k] for k in z.files}
        U = b['n_units']; o = np.argsort(d['target'], kind='stable').reshape(N, 4)[:, :R]; ev, pre = B.extract_trial_features(d, U, 'rc12', transform); aux = B.extract_fine_spike_tensors(d, U)[1]
        with np.load(DATA / get(s, 'task', 'task1')['path']) as z: t = {k: z[k] for k in z.files}
        e1, p1 = B.extract_trial_features(t, U, 'rc12', transform); a1 = B.extract_fine_spike_tensors(t, U)[1]; row = np.argsort(lab[j]); assert (lab[j][row] == np.arange(340)).all()    # row c = glyph c
        f = lambda x: x.reshape(340, 20, *x.shape[1:])[row]
        yt, yx = B.preprocess_train_and_test_same_session(ev[o], pre[o], f(e1), f(p1)); Ytr.append(yt); X.append(yx); A.append(B.zscore_session(f(a1), ref=aux[o])[0])
    W = B.fit_unit_spatial_whitener(Ytr, alpha=.45); X = np.stack([B.make_dual_channel_neural(y, W) for y in X])
    # OCF for the soft targets of new glyphs: a linear fit from blurred correlations on known training pairs
    a = (pictures()[0] >= 128).astype('f4'); allp = np.concatenate([a, img]); u = [blur_unit(allp, k) for k in (1, 2, 4)]; C = np.stack([x @ x.T for x in u] + [np.minimum.outer(allp.mean((1, 2)), allp.mean((1, 2)))]); S = utility(); r = np.random.default_rng(0); i, k = r.integers(0, N, (2, 200000)); ok = i != k; i, k = i[ok], k[ok]
    D = lambda c: np.stack([*c, *(c[:3]**2), np.ones_like(c[0])], -1); w = np.linalg.lstsq(D(C[:, i, k]), S[i, k], rcond=None)[0]; O = (D(C) @ w).astype('f4'); print('soft-target fit corr', np.corrcoef(D(C[:, i, k]) @ w, S[i, k])[0, 1].round(3)); O[:N, :N] = S; np.fill_diagonal(O, 100)
    out = dict(X=X.astype('f4'), A=np.stack(A).astype('f4'), raw=np.stack([gaussian_filter(x, .5) for x in img])[:, None].astype('f4'), O=O); np.savez(p, **out); print('extra', {k: v.shape for k, v in out.items()}, flush=True); return out
