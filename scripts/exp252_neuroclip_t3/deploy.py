"""EXP252: score the real Task 3 test trials with the models trained on repeats 0-2, using the same three-repeat normalisation the
held-out trials went through, so the held-out fusion weights apply unchanged. No test labels exist.
  python deploy.py nc --name anscombe:0: --name anscombe:1:_t1      -> ll_{mouse}_{transform}_test_mg_sd{seed}{tag}.npy
  python deploy.py cross --seeds 0                                  -> ll_{mouse}_cross_test_sd{seeds}.npy
"""
import argparse, json, time
import numpy as np, torch
import v10_blocks as B, v10_encoder as E
from nc import DATA, DEV, N, OUT, pictures
M = ('mice1', 'mice2'); GRID = [(y, x) for y in range(-3, 4) for x in range(-3, 4)]


def queries(mouse, transform):
    """test trials [4, N, ...] normalised by repeats 0-2 of their own session: (dual-channel X, aux, plain Y), in catalogue order"""
    p = OUT / f'test3_{mouse}_{transform}.npz'
    if p.exists(): return dict(np.load(p))
    cat = json.loads((DATA / 'catalog.json').read_text())['blocks']; Yt, Yq, Aq, ids = [], [], [], []
    for j in range(1, 5):
        g = lambda k, v: [b for b in cat if b['mouse'] == mouse and b['session'] == f'session{j}' and b.get(k) == v][0]; b = g('split', 'train'); U = b['n_units']
        with np.load(DATA / b['path']) as z: d = {k: z[k] for k in z.files}
        with np.load(DATA / g('task', 'task3')['path']) as z: t = {k: z[k] for k in z.files}
        o = np.argsort(d['target'], kind='stable').reshape(N, 4)[:, :3]; ev, pre = B.extract_trial_features(d, U, 'rc12', transform); e1, p1 = B.extract_trial_features(t, U, 'rc12', transform)
        a, q = B.preprocess_train_and_test_same_session(ev[o], pre[o], e1[:, None], p1[:, None]); Yt.append(a); Yq.append(q[:, 0]); ids.append([str(s) for s in t['sample_ids']])
        Aq.append(B.zscore_session(B.extract_fine_spike_tensors(t, U)[1][:, None], ref=B.extract_fine_spike_tensors(d, U)[1][o])[0][:, 0])
    W = B.fit_unit_spatial_whitener(Yt, alpha=.45); out = dict(X=np.stack([B.make_dual_channel_neural(q[:, None], W)[:, 0] for q in Yq]), A=np.stack(Aq), Y=np.stack(Yq), ids=np.array(ids)); np.savez(p, **out); return out


def nc(names, tau=.5, prior=.15):
    raw = torch.as_tensor(pictures()[1], device=DEV); fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV); ac = lambda: torch.autocast(torch.device(DEV).type, dtype=torch.bfloat16); q = lambda v: torch.tensor(float(v), device=DEV)
    for spec in names:
        tr, sd, tag = spec.split(':')
        for mouse in M:
            f = OUT / f'll_{mouse}_{tr}_test_mg_sd{sd}{tag}.npy'; t0 = time.time()
            if f.exists(): continue
            d = queries(mouse, tr); ck = torch.load(OUT / f'm_{mouse}_{tr}_sd{sd}{tag}.pt', weights_only=False); m = B.NeuroCLIPNet(d['X'].shape[3], 12, 4, in_ch_vis=fe.out_ch).to(DEV); m.load_state_dict(ck['state_dict']); m.eval(); sh = ck['shifts']; out = np.zeros((4, N, N), 'f4')
            with torch.inference_mode():
                for s in range(4):
                    X, A = [torch.as_tensor(d[k][s], device=DEV) for k in ('X', 'A')]
                    with ac(): z = torch.cat([m.encode_neural(X[i:i+256], A[i:i+256], sess_idx=s) for i in range(0, N, 256)]).float() * m.logit_scale.exp().clamp(max=50.)
                    L = None
                    for y, x in GRID:
                        with ac(): v = torch.cat([m.encode_visual(fe(B.warp_raw_bicubic(raw[i:i+256], q(sh[s, 0] + y), q(sh[s, 1] + x)))) for i in range(0, N, 256)]).float()
                        S = z @ v.T / tau - prior * (y * y + x * x); L = S if L is None else torch.logaddexp(L, S)
                    out[s] = (tau * L).cpu().numpy()
            assert np.isfinite(out).all(); np.save(f, out); print(f.name, f'{time.time()-t0:.0f}s', flush=True)


def cross(seeds, tag=''):
    from cross import packs
    pk = packs(); raw1 = pictures()[1]; fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV); models, shs = [], []
    for s in seeds:
        ck = torch.load(OUT / f'cross_sd{s}{tag}.pt', weights_only=False); q = E.V6CrossMouseModel(ck['specs'], in_ch=fe.out_ch, use_sp_resid=True).to(DEV); q.load_state_dict(ck['state']); q.eval(); models.append(q); shs.append(ck['shifts'])
    for m in M:
        t0 = time.time(); p = pk[m]; D = p['U'] * p['B']; sh = np.mean([x[m] for x in shs], 0); Q = queries(m, 'pow75')['Y'].reshape(4, N, D)
        pred = np.stack([E.predict_v6_tta(models, m, raw1, fe, 0., 0., sess_idx=s, per_model_shifts=[tuple(map(float, x[m][s])) for x in shs], tta=True, device=DEV) for s in range(4)]); e3 = [y.mean(1).reshape(N, D) for y in p['Y_list']]
        def other(emp):
            out = []
            for s in range(4):
                o = [k for k in range(4) if k != s]; w = np.exp(-.5 * ((sh[o] - sh[s])**2).sum(1) / 2.5**2); w /= max(w.sum(), 1e-8); out.append(sum(a * emp[k] for a, k in zip(w, o)))
            return out
        sc = E.CalibratedWhitenedScorer(alpha=.45).fit_basis(p['res'], pred.mean(0)); Wi = np.linalg.inv(sc.W); V = [sc.estimate_trial_var_from_block(y.reshape(N, 3, D)) for y in p['Y_list']]
        # weights and calibration from repeat 3 of all four sessions; then repeat 3 joins the empirical averages for the test trials
        sv = E.CalibratedWhitenedScorer(alpha=.45); sv.W = sc.W.copy(); sv.V_base = sc.V_base.copy(); src = [np.concatenate(a) for a in (pred, e3, other(e3))]; y = np.concatenate(p['val']); w = E.fit_eb_weights(sv.W, y, src, ridge_w=100.); sv.fit_calibration(y, E.apply_eb_weights(sv.W, w, src, W_inv=Wi), n_trials=1.)
        e4 = [(3 * a + v) / 4 for a, v in zip(e3, p['val'])]; o4 = other(e4); ll = np.stack([sv.score_ll(Q[s], E.apply_eb_weights(sv.W, w, [pred[s], e4[s], o4[s]], W_inv=Wi), V_query=V[s], n_trials=1., kappa=.5) for s in range(4)]).astype('f4'); assert np.isfinite(ll).all()
        np.save(OUT / f"ll_{m}_cross_test_sd{'-'.join(map(str, seeds))}{tag}.npy", ll); print(m, 'cross test', ll.shape, f'{time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('cmd'); a.add_argument('--name', action='append', default=[]); a.add_argument('--seeds', default='0'); a.add_argument('--tag', default=''); a = a.parse_args()
    nc(a.name) if a.cmd == 'nc' else cross([int(s) for s in a.seeds.split(',')], a.tag)
