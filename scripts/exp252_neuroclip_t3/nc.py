"""EXP252: local Apple-GPU port of the v10 NeuroCLIP Task 3 decoder.

Trains on repeats 0-2 of all four training sessions and scores repeat 3, which is never seen in training,
normalisation or whitening. Usage:
  python nc.py data  --mouse mice1
  python nc.py train --mouse mice1 --seed 0 [--epochs 100] [--shifts file.json]
With --full, trains on all four repeats and decodes the real Task 3 test trials instead (no labels, no score).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import v10_blocks as B

DATA = REPO.parent / 'Untitled/data/official_dataset'
OUT = REPO / 'runs/exp252_neuroclip_t3'
N = 2748
DEV = 'mps' if torch.backends.mps.is_available() else 'cuda:0' if torch.cuda.is_available() else 'cpu'

def pictures():
    raw = np.load(DATA / 'train/pictures.npz')['images']
    return raw, (raw.astype('f4') / 255)[:, None]

def build(mouse, transform='anscombe', full=False):
    p = OUT / f"data_{mouse}_{transform}{'_full' if full else ''}.npz"
    if p.exists():
        return dict(np.load(p))
    cat = json.loads((DATA / 'catalog.json').read_text())
    bl = sorted([b for b in cat['blocks'] if b['split'] == 'train' and b['mouse'] == mouse], key=lambda b: b['session'])
    assert len(bl) == 4
    test = {b['session']: b for b in cat['blocks'] if b['split'] == 'test' and b['task'] == 'task3' and b['mouse'] == mouse}
    assert len(test) == 4
    Ytr, Yva, Atr, Ava, names = [], [], [], [], []
    for b in bl:
        with np.load(DATA / b['path']) as z:
            d = {k: z[k] for k in z.files}
        U = b['n_units']
        ev, pre = B.extract_trial_features(d, U, 'rc12', transform)
        _, aux = B.extract_fine_spike_tensors(d, U)
        order = np.argsort(d['target'], kind='stable').reshape(N, 4)   # repeats in presentation order
        assert (d['target'][order] == np.arange(N)[:, None]).all()
        ev, pre, aux = ev[order], pre[order], aux[order]
        if full:
            with np.load(DATA / test[b['session']]['path']) as z:
                d = {k: z[k] for k in z.files}
            assert (np.diff(d['group_ptr']) == 1).all() and len(d['sample_ids']) == N
            ev2, pre2 = B.extract_trial_features(d, U, 'rc12', transform); aux2 = B.extract_fine_spike_tensors(d, U)[1]
            names.append([str(q) for q in d['sample_ids']])
            ev, pre, aux = [np.concatenate([q, w[:, None]], 1) for q, w in ((ev, ev2), (pre, pre2), (aux, aux2))]
        R = ev.shape[1] - 1                                            # last slot is the query: repeat 3, or the test trial
        yt, yv = B.preprocess_train_and_test_same_session(ev[:, :R], pre[:, :R], ev[:, R:], pre[:, R:])
        Ytr.append(yt); Yva.append(yv)
        Atr.append(B.zscore_session(aux[:, :R], ref=aux[:, :R])[0])
        Ava.append(B.zscore_session(aux[:, R:], ref=aux[:, :R])[0])
    W = B.fit_unit_spatial_whitener(Ytr, alpha=.45)
    out = dict(Xtr=np.stack([B.make_dual_channel_neural(y, W) for y in Ytr]), Xva=np.stack([B.make_dual_channel_neural(y, W) for y in Yva]),
               Atr=np.stack(Atr), Ava=np.stack(Ava))
    if full: out['sample_ids'] = np.array(names)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(p, **out)
    return out

def utility():
    """Exact OCF table when built (ocf_exact.npy: [pred, truth]); only the soft training targets use it."""
    p = OUT / 'ocf_exact.npy'
    if p.exists():
        return np.load(p)
    print('WARNING: exact OCF table missing, soft targets use the approximate table', flush=True)
    return np.load(REPO.parent / 'Untitled/.cache_tmp/hybrid_exact_ocf_2748.npz')['S']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd'); ap.add_argument('--mouse', default='mice1'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=100); ap.add_argument('--shifts'); ap.add_argument('--tag', default='')
    ap.add_argument('--shift_lr', type=float, default=.05); ap.add_argument('--transform', default='anscombe')
    ap.add_argument('--full', action='store_true'); ap.add_argument('--t1', action='store_true', help='add Task 1 test trials as extra classes')
    a = ap.parse_args(); t0 = time.time()
    d = build(a.mouse, a.transform, a.full)
    print({k: v.shape for k, v in d.items()}, f'{time.time()-t0:.0f}s', flush=True)
    if a.cmd == 'train':
        raw, raw1 = pictures()
        fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV)
        sh = np.zeros((4, 2), 'f4') if not a.shifts else np.array(json.loads(Path(a.shifts).read_text())[a.mouse], 'f4')
        t0 = time.time()
        log = lambda ep, v, q: print(f'ep {ep} loss {v:.4f} {time.time()-t0:.0f}s shifts {q.round(1).tolist()}', flush=True) if ep < 3 or ep % 10 == 9 else None
        seed = 9200 + a.seed * 31 + (0 if a.mouse == 'mice1' else 500)
        ex, rt, O = None, raw1, None
        if a.t1:
            from t1_extra import extra
            q = extra(a.mouse, a.transform, a.full); ex, rt, O = (q['X'], q['A']), np.concatenate([raw1, q['raw']]), q['O']
        m = B.train_neuroclip(rt, fe, list(d['Xtr']), list(d['Atr']), sh, utility() if O is None else O, epochs=a.epochs, seed=seed, device=DEV, log=log, shift_lr=a.shift_lr, extra=ex)
        sh = m.learned_shifts
        n = sum(p.numel() for p in m.parameters()); assert n >= 300000
        print('params', n, 'train s', round(time.time() - t0), flush=True)
        lls = np.stack([B.extract_neuroclip_embs_tta([m], raw1, fe, d['Xva'][s], d['Ava'][s], sh[s, 0], sh[s, 1], sess_idx=s, device=DEV)[3] for s in range(4)])
        assert lls.shape == (4, N, N) and np.isfinite(lls).all()
        name = f"{a.mouse}_{a.transform}{'_full' if a.full else ''}_sd{a.seed}{a.tag}"
        np.save(OUT / f'll_{name}.npy', lls)
        torch.save(dict(state_dict={k: v.cpu() for k, v in m.state_dict().items()}, shifts=sh, seed=seed, epochs=a.epochs), OUT / f'm_{name}.pt')
        if not a.full: print('top1 by session', [(l.argmax(1) == np.arange(N)).mean().round(4) for l in lls], flush=True)
        print('total s', round(time.time() - t0), flush=True)
