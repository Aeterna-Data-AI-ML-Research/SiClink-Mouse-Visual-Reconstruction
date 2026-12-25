"""EXP252: local Apple-GPU port of the v10 CrossMouse encoder for Task 3.

One visual model is shared by both mice and predicts every unit's response; a trial is decoded by calibrated Gaussian
likelihood against model and measured templates. Validation trains on repeats 0-2 and scores repeat 3; every calibration
constant for a session comes from the other three sessions.
  python cross.py train --seed 0 [--epochs 90]     then     python cross.py score --seeds 0
"""
import argparse, json, time
import numpy as np, torch
import v10_blocks as B
import v10_encoder as E
from nc import DATA, DEV, N, OUT, pictures, utility

M = ('mice1', 'mice2')
ALL = np.arange(N)


def packs():
    out = {}
    cat = json.loads((DATA / 'catalog.json').read_text())
    for m in M:
        p = OUT / f'cross_data_{m}.npz'
        if not p.exists():
            Ytr, Yva, raw = [], [], []
            for b in sorted([b for b in cat['blocks'] if b['split'] == 'train' and b['mouse'] == m], key=lambda b: b['session']):
                with np.load(DATA / b['path']) as z:
                    d = {k: z[k] for k in z.files}
                ev, pre = B.extract_trial_features(d, b['n_units'], 'rc12', 'pow75')
                o = np.argsort(d['target'], kind='stable').reshape(N, 4)
                ev, pre = ev[o], pre[o]
                a, v = B.preprocess_train_and_test_same_session(ev[:, :3], pre[:, :3], ev[:, 3:], pre[:, 3:])
                Ytr.append(a); Yva.append(v[:, 0]); raw.append(ev[:, :3])
            np.savez(p, Ytr=np.stack(Ytr), Yva=np.stack(Yva), mask=E.detect_train_sess_unit_mask(raw, ratio_thresh=4.0))
        z = np.load(p); Y, V = z['Ytr'], z['Yva']; U, T = Y.shape[3:]; D = U * T
        res = np.concatenate([(y - y.mean(1, keepdims=True)).reshape(-1, D) for y in Y]) * np.sqrt(1.5)
        out[m] = dict(Y_list=list(Y), W=E.compute_whitener(res, alpha=.60), init_shifts=np.array(json.loads((OUT / 'shifts.json').read_text())[m], 'f4'),
                      su_mask=z['mask'], U=U, B=T, val=V.reshape(4, N, D), res=res)
    return out


def score(seeds, tag=''):
    pk = packs(); raw1 = pictures()[1]; fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV); models = []; shs = []
    for s in seeds:
        ck = torch.load(OUT / f'cross_sd{s}{tag}.pt', weights_only=False)
        q = E.V6CrossMouseModel(ck['specs'], in_ch=fe.out_ch, use_sp_resid=True).to(DEV); q.load_state_dict(ck['state']); q.eval(); models.append(q); shs.append(ck['shifts'])
    for m in M:
        p = pk[m]; D = p['U'] * p['B']; sh = np.mean([x[m] for x in shs], 0)
        pred = np.stack([E.predict_v6_tta(models, m, raw1, fe, 0., 0., sess_idx=s, per_model_shifts=[tuple(map(float, x[m][s])) for x in shs], tta=True, device=DEV) for s in range(4)])
        emp = [y.mean(1).reshape(N, D) for y in p['Y_list']]; oth = []
        for s in range(4):
            o = [k for k in range(4) if k != s]; w = np.exp(-.5 * ((sh[o] - sh[s])**2).sum(1) / 2.5**2); w /= max(w.sum(), 1e-8)
            oth.append(sum(a * emp[k] for a, k in zip(w, o)))
        sc = E.CalibratedWhitenedScorer(alpha=.45).fit_basis(p['res'], pred.mean(0)); Wi = np.linalg.inv(sc.W); ll = []
        V = [sc.estimate_trial_var_from_block(y.reshape(N, 3, D)) for y in p['Y_list']]
        for s in range(4):
            c = [k for k in range(4) if k != s]; sv = E.CalibratedWhitenedScorer(alpha=.45); sv.W = sc.W.copy(); sv.V_base = sc.V_base.copy()
            src = [np.concatenate([a[k] for k in c]) for a in (pred, emp, oth)]; y = np.concatenate([p['val'][k] for k in c])
            w = E.fit_eb_weights(sv.W, y, src, ridge_w=100.); sv.fit_calibration(y, E.apply_eb_weights(sv.W, w, src, W_inv=Wi), n_trials=1.)
            ll.append(sv.score_ll(p['val'][s], E.apply_eb_weights(sv.W, w, [pred[s], emp[s], oth[s]], W_inv=Wi), V_query=V[s], n_trials=1., kappa=.5))
        ll = np.stack(ll).astype('f4'); assert ll.shape == (4, N, N) and np.isfinite(ll).all()
        name = '-'.join(map(str, seeds)) + tag; np.save(OUT / f'll_{m}_cross_sd{name}.npy', ll)
        print(m, 'top1 by session', [round(float((q.argmax(1) == ALL).mean()), 4) for q in ll], 'shifts', sh.round(1).tolist(), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('cmd'); a.add_argument('--seed', type=int, default=0); a.add_argument('--seeds', default='0')
    a.add_argument('--epochs', type=int, default=90); a.add_argument('--tag', default=''); a.add_argument('--t1', action='store_true'); a = a.parse_args()
    if a.cmd == 'train':
        pk = packs(); fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV); t0 = time.time()
        log = lambda e, v: print(f'ep {e} loss {v:.4f} {time.time()-t0:.0f}s', flush=True) if e < 3 or e % 10 == 9 else None
        raw, O, rows = pictures()[1], utility(), ALL
        if a.t1:                                       # Task 1 trials as 2 x 340 extra rows; each of their 3 'repeats' is the mean of 3 trials
            from t1_extra import extra
            for m in M:
                x = extra(m, 'pow75', False); y = x['X'][:, :, :18, 0].astype('f4'); y = y.reshape(4, 340, 6, 3, *y.shape[3:]).mean(3)
                pk[m]['Y_list'] = [np.concatenate([Y, y[s][:, :3], y[s][:, 3:]]) for s, Y in enumerate(pk[m]['Y_list'])]
            g = np.r_[ALL, np.arange(N, N + 340), np.arange(N, N + 340)]; raw = np.concatenate([raw, x['raw'], x['raw']]); O = x['O'][np.ix_(g, g)]; rows = np.arange(len(g)); print('rows', len(rows), flush=True)
        q, sh = E.train_v6_cross_mouse(raw, pk, rows, fe, O_dir=O, lam_aux=50., tau_m=6., epochs=a.epochs, batch_size=64, lr=2.5e-3, seed=8200 + 17 * a.seed, device=DEV, log=log)
        assert sum(p.numel() for p in q.parameters()) >= 300000
        torch.save(dict(state={k: v.cpu() for k, v in q.state_dict().items()}, specs=q.mouse_specs, shifts=sh, epochs=a.epochs), OUT / f'cross_sd{a.seed}{a.tag}.pt')
        print('done', round(time.time() - t0), 's', flush=True); score([a.seed], a.tag)
    else:
        score(a.seeds.split(','), a.tag)
