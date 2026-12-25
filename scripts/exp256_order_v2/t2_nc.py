"""EXP256: our NeuroCLIP decoders (trained on sessions 1-4) applied to the Task 2 session: neural embeddings averaged over the four trials, stimulus shift of the new session found without labels.
Judged on mouse 1 with the order solution as truth. Saves t2_nc_{mouse}.npy [group, character] (log scale, single-trial units)"""
import sys, json, time, numpy as np, torch
from pathlib import Path
from nce import OUT; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp252_neuroclip_t3'))
from nc import B, DATA, OUT as X2, N, DEV, pictures
cat = json.loads((DATA / 'catalog.json').read_text())['blocks']; raw = torch.as_tensor(pictures()[1], device=DEV); ac = lambda: torch.autocast(torch.device(DEV).type, dtype=torch.bfloat16); ar = np.arange(N)
def npz(m, s, **k):
    b = [b for b in cat if b['mouse'] == m and b['session'] == f'session{s}' and all(b.get(a) == c for a, c in k.items())][0]
    with np.load(DATA / b['path']) as z: return {q: z[q] for q in z.files}, b['n_units']
def feats(d, U, o): ev, pre = B.extract_trial_features(d, U, 'rc12', 'anscombe'); return ev[o], pre[o], B.extract_fine_spike_tensors(d, U)[1][o]
for m in ('mice1', 'mice2'):
    t0 = time.time(); f = OUT / f't2_ncfeat_{m}.npz'
    if not f.exists():
        Y = {3: [], 4: []}
        for s in range(1, 5):
            d, U = npz(m, s, split='train'); o = np.argsort(d['target'], kind='stable').reshape(N, 4); ev, pre, _ = feats(d, U, o)
            for R in Y: Y[R].append(B.preprocess_train_and_test_same_session(ev[:, :R], pre[:, :R], ev[:, :1], pre[:, :1])[0])
        d, U = npz(m, 5, task='task2'); ev, pre, aux = feats(d, U, np.arange(4 * N).reshape(N, 4)); y = B.preprocess_train_and_test_same_session(ev, pre, ev[:, :1], pre[:, :1])[0]; A = B.zscore_session(aux, ref=aux)[0]
        np.savez(f, A=A, **{f'X{R}': B.make_dual_channel_neural(y, B.fit_unit_spatial_whitener(Y[R], alpha=.45)) for R in Y}); print(m, 'features', f'{time.time()-t0:.0f}s', flush=True)
    d = np.load(f); truth = np.load(OUT / f'groups_{m}_5.npz')['R'].argmax(1) if m == 'mice1' else None; tot = 0
    for ck, R in ((f'm_{m}_anscombe_full_sd2_t1', 4), (f'm_{m}_anscombe_sd1_t1', 3), (f'm_{m}_anscombe_sd0', 3)) + (((f'm_{m}_anscombe_full_sd4_t1', 4),) if m == 'mice2' else ()):
        fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV); c = torch.load(X2 / f'{ck}.pt', weights_only=False); X, A = torch.as_tensor(d[f'X{R}'], device=DEV).float(), torch.as_tensor(d['A'], device=DEV).float(); net = B.NeuroCLIPNet(X.shape[3], 12, 4, in_ch_vis=fe.out_ch).to(DEV); net.load_state_dict(c['state_dict']); net.eval(); sh = np.asarray(c['shifts'])
        with torch.inference_mode():
            sc = float(net.logit_scale.exp().clamp(max=50.)); z = 0
            for q in range(4):
                with ac(): e = torch.cat([net.encode_neural(X[i:i+256, q], A[i:i+256, q], sess_idx=None) for i in range(0, N, 256)]).float()
                z = z + torch.nn.functional.normalize(e, dim=-1) / 4
            def L(y, x):
                with ac(): v = torch.cat([net.encode_visual(fe(B.warp_raw_bicubic(raw[i:i+256], torch.tensor(float(y), device=DEV), torch.tensor(float(x), device=DEV)))) for i in range(0, N, 256)]).float()
                return sc * z @ torch.nn.functional.normalize(v, dim=-1).T
            c0 = sh.mean(0); grid = [(c0[0] + a, c0[1] + b) for a in (-3, -1.5, 0, 1.5, 3) for b in (-3, -1.5, 0, 1.5, 3)]; Ls = torch.stack([L(*g) for g in grid]); ev = torch.stack([(torch.logsumexp(l * 2, 1)).mean() for l in Ls]); w = torch.softmax((ev - ev.max()) * 20, 0); S = torch.logsumexp(Ls * 2 + torch.log(w + 1e-9)[:, None, None], 0) / 2
        S = S.cpu().numpy(); b = grid[int(ev.argmax())]; tot = tot + S; rk = lambda S: '' if truth is None else f'right {(S.argmax(1) == truth).mean():.3f}'
        print(m, ck, 'scale', round(sc, 1), 'train shifts', sh.round(1).tolist(), 'session 5 shift', np.round(b, 1), rk(S), f'{time.time()-t0:.0f}s', flush=True)
    np.save(OUT / f't2_nc_{m}.npy', tot / (3 + (m == 'mice2'))); print(m, 'three models together', rk(tot), flush=True)
