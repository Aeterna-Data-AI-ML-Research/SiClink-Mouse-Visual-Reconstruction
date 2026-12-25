"""EXP255: second opinion on the gallery from NeuroCLIP seed 0, which was trained without any Task 1 trial. Known characters are the control."""
import json, sys, time
import numpy as np, torch
from audit import OUT, R, pool, X2, M, DATA, DEV, N
import v10_blocks as B
ch, im = pool(); z0 = np.load(OUT / 'audit.npz'); gal = z0['gal']; ix = {c: i for i, c in enumerate(ch)}; key = {(p >= 128).tobytes(): i for i, p in reversed(list(enumerate(im)))}; v = np.load(X2 / 'v10_t1t2.npz')
raw = torch.as_tensor(im.astype('f4')[:, None] / 255, device=DEV); fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV); cat = json.loads((DATA / 'catalog.json').read_text())['blocks']; per = {}; ac = lambda: torch.autocast('mps', dtype=torch.bfloat16); t0 = time.time()
kn = np.flatnonzero(gal < 300); nw = np.flatnonzero(gal >= 300)
for m in M:
    f = OUT / f'nc_{m}.npz'
    if not f.exists():
        Yt, Yq, Aq = [], [], []
        for j in range(1, 5):
            g = lambda k, q: [b for b in cat if b['mouse'] == m and b['session'] == f'session{j}' and b.get(k) == q][0]; b = g('split', 'train'); U = b['n_units']
            with np.load(DATA / b['path']) as z: d = {k: z[k] for k in z.files}
            with np.load(DATA / g('task', 'task1')['path']) as z: t = {k: z[k] for k in z.files}
            o = np.argsort(d['target'], kind='stable').reshape(N, 4)[:, :3]; ev, pre = B.extract_trial_features(d, U, 'rc12', 'anscombe'); e1, p1 = B.extract_trial_features(t, U, 'rc12', 'anscombe'); q = lambda x: x.reshape(340, 20, *x.shape[1:])
            a, y = B.preprocess_train_and_test_same_session(ev[o], pre[o], q(e1), q(p1)); Yt.append(a); Yq.append(y); Aq.append(B.zscore_session(q(B.extract_fine_spike_tensors(t, U)[1]), ref=B.extract_fine_spike_tensors(d, U)[1][o])[0])
        W = B.fit_unit_spatial_whitener(Yt, alpha=.45); ck = torch.load(X2 / f'm_{m}_anscombe_sd0.pt', weights_only=False); net = B.NeuroCLIPNet(U, 12, 4, in_ch_vis=fe.out_ch).to(DEV); net.load_state_dict(ck['state_dict']); net.eval(); sh = ck['shifts']; zn, zv = [], []; c = lambda x: torch.tensor(float(x), device=DEV)
        with torch.inference_mode():
            for s in range(4):
                X = torch.as_tensor(B.make_dual_channel_neural(Yq[s], W).reshape(6800, 2, U, 12), device=DEV); A = torch.as_tensor(Aq[s].reshape(6800, U, 2), device=DEV)
                with ac():
                    zn.append(torch.cat([net.encode_neural(X[i:i+256], A[i:i+256], sess_idx=s) for i in range(0, 6800, 256)]).float().reshape(340, 20, -1).mean(1).cpu().numpy())
                    zv.append(sum(torch.cat([net.encode_visual(fe(B.warp_raw_bicubic(raw[i:i+256], c(sh[s, 0] + y), c(sh[s, 1] + x)))) for i in range(0, len(raw), 256)]).float() for y in (-1, 0, 1) for x in (-1, 0, 1)).cpu().numpy() / 9)
        np.savez(f, zn=np.stack(zn), zv=np.stack(zv))
    z = np.load(f); L = 0
    for s in range(4):
        lab = np.array([key[(x >= 128).tobytes()] for x in v[f'task1_{m}_session{s+1}']]); a = np.stack([z['zn'][s][lab == g].mean(0) if (lab == g).any() else np.zeros(z['zn'].shape[-1]) for g in gal]); b = z['zv'][s]
        a, b = a - a.mean(0), b - b[gal[kn]].mean(0); r = a[kn] - b[gal[kn]] * ((a[kn] * b[gal[kn]]).sum() / (b[gal[kn]]**2).sum()); C = r.T @ r / len(kn); C = .7 * C + .3 * np.eye(len(C)) * np.trace(C) / len(C); g = (a[kn] * b[gal[kn]]).sum() / (b[gal[kn]]**2).sum(); K = np.linalg.cholesky(np.linalg.inv(C)); a, b = a @ K, g * b @ K
        L = L - .5 * ((a**2).sum(1)[:, None] + (b**2).sum(1)[None] - 2 * a @ b.T)
    per[m] = L
tot = per['mice1'] + per['mice2']; rk = lambda t, i: (t[i] > t[i, gal[i]][:, None]).sum(1)
for n, l in (*per.items(), ('both', tot)): print(n, 'known ranked first', (rk(l, kn) == 0).mean().round(3), 'inferred ranked first', (rk(l, nw) == 0).mean().round(3), 'not first', [ch[gal[i]] for i in nw if rk(l, [i])[0]])
lead = np.array([np.delete(tot[r], gal[r]).max() - tot[r, gal[r]] for r in kn]); print('known: misleading leads', np.sort(lead[lead > 0]).round(1).tolist(), 'typical margin', np.median(lead).round(1))
for a, b in (('杄', '䄭'), ('圸', '㢫'), ('妟', '旻'), ('奻', '砇'), ('杍', '㺭')):
    r = int(np.flatnonzero(gal == ix[a])[0]); print(f'  {b} over {a}: NeuroCLIP {tot[r, ix[b]] - tot[r, ix[a]]:+.1f} (m1 {per["mice1"][r, ix[b]] - per["mice1"][r, ix[a]]:+.1f}, m2 {per["mice2"][r, ix[b]] - per["mice2"][r, ix[a]]:+.1f}) | CrossMouse {z0["tot"][r, ix[b]] - z0["tot"][r, ix[a]]:+.1f}')
np.savez(OUT / 'nc_audit.npz', gal=gal, tot=tot, m1=per['mice1'], m2=per['mice2']); print(round(time.time() - t0), 's')
