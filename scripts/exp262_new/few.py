"""EXP262, research only: is mouse 2 behind mouse 1 in Task 3 because it has fewer neurons? (idea 5 of Claude Fable 5.2, also asked by Grok 4.7)
The same network (arnet6.py, first stage, no filled neighbours) is trained on mouse 1 with 78 of its 134 neurons, on all 134, and on mouse 2 with its 78. Hidden trials are labelled training trials, placed among ALL open places, without the decoder.
  few.py prep root         (rented machine) one folder per version with its own copy of the code and the files with fewer neurons
  few.py judge root        bits and share named right for every version
Not cut to 78: the three picture models behind the usual response (they learned from all neurons), which can only help the 78-neuron versions."""
import re
import shutil
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
G = 2748
V = {'all134': ('mice1', None), 'random78a': ('mice1', 1), 'random78b': ('mice1', 2), 'busiest78': ('mice1', 'top'), 'mouse2': ('mice2', None)}
R = Path(sys.argv[2])
if sys.argv[1] == 'prep':
    for v, (m, how) in V.items():
        D, src = R / v / 'runs/exp256_order_v2', R / 'full/runs/exp256_order_v2'
        shutil.copytree(R / 'full/scripts', R / v / 'scripts', dirs_exist_ok=True)
        D.mkdir(parents=True, exist_ok=True)
        (R / v / 'runs/exp259_overnight').mkdir(parents=True, exist_ok=True)
        for f in ('joint_t1.npz', 'joint_g3h.npz', 'passes_p2_mice1.npz', 'passes_p2_mice2.npz', 'groups_mice1_5.npz', 'groups_mice2_5_n2.npz', 't2_ad_mice1.npz', 't2_ad_mice2.npz'):
            if not (D / f).exists():
                (D / f).symlink_to(src / f)
        E = {j: dict(np.load(src / f'ev_{m}_{j}.npz')) for j in range(1, 6)}
        U = int(E[1]['units'])
        rate = sum(np.bincount(E[j]['u'][E[j]['kind'] == 0][E[j]['t'][E[j]['kind'] == 0] >= 0], minlength=U) / (E[j]['kind'] == 0).sum() for j in range(1, 5)) / 4
        keep = np.arange(U) if how is None else np.sort(np.argsort(-rate)[:78]) if how == 'top' else np.sort(np.random.default_rng(how).permutation(U)[:78])
        new = np.full(256, 255)
        new[keep] = np.arange(len(keep))
        for j, e in E.items():
            t, u = e['t'].copy(), new[e['u']].astype('u1')
            t[u == 255] = -1
            o = np.argsort(t < 0, axis=1, kind='stable')
            t, u = np.take_along_axis(t, o, 1), np.take_along_axis(u, o, 1)
            n = int((t >= 0).sum(1).max())
            u[t < 0] = 0
            np.savez(D / f'ev_{m}_{j}.npz', **{**e, 't': t[:, :n], 'u': u[:, :n], 'units': np.int64(len(keep))})
        c = np.load(R / 'full/runs/exp259_overnight/crosspred.npz')
        np.savez(R / v / 'runs/exp259_overnight/crosspred.npz', **{f'{m}_{i}': c[f'{m}_{i}'].reshape(G, U, 12)[:, keep].reshape(G, -1) for i in (0, 1)})
        p = R / v / 'scripts/exp256_order_v2/arnet6.py'
        s = p.read_text()
        a = """gap = np.load(OUT / f"gaps_{opt['gaps']}_{mo.m}_{j}.npz")['gap'].astype(int)      # [trial, 160], Task 3 trials first, then the hidden ones\n"""
        b = "rows = torch.as_tensor(np.r_[4 * G + np.arange(G), 4 * mo.hid[j] + 3].astype(int), device=dev)\n"
        assert s.count(a) == 1 and s.count(b) == 1
        s = s.replace(a, "free = np.flatnonzero(x.at.cpu().numpy() < 0)\n                gap = np.tile(free, (len(mo.hid[j][::2]), 1))                # every open place\n")
        s = s.replace(b, "rows = torch.as_tensor(4 * mo.hid[j][::2] + 3, device=dev)\n                out[f'gap{j}'], out[f'true{j}'] = free, mo.hid[j][::2]\n")
        s = s.replace("out[f'll{j}'] = np.repeat(LL[:, :, None] / 3, 3, 2)", "out[f'll{j}'] = LL")
        p.write_text(s)
        print(v, m, len(keep), 'neurons, spikes per trial', rate[keep].sum().round(0), flush=True)
else:
    base = {}
    if sys.argv[1] == 'tags':                                          # argap_{tag}_{mouse}.npz in the root, first tag of a mouse = reference
        V = {f.stem[6:-6]: (f.stem[-5:], None) for f in sorted(R.glob('argap_*.npz'))}
    for v, (m, _) in V.items():
        f = R / v / f'argap_{v}_{m}.npz'
        f = R / f'argap_{v}_{m}.npz' if sys.argv[1] == 'tags' else f if f.exists() else R / v / f'runs/exp256_order_v2/argap_{v}_{m}.npz'
        if not f.exists():
            continue
        z, q = np.load(f), []
        L = [(z[f'll{j}'].astype('f8'), z[f'gap{j}'] % G, z[f'true{j}']) for j in range(1, 5)]

        def out(w):
            r = []
            for l, c, t in L:
                s = w * l
                s = s - logsumexp(s, 1, keepdims=True)
                P = np.zeros((len(l), G))
                for i in range(len(l)):
                    P[i] = np.bincount(c, np.exp(s[i]), G)
                r.append(np.c_[np.log2(P[np.arange(len(l)), t] + 1e-6) + np.log2(G), P.argmax(1) == t])
            return np.concatenate(r)
        w = minimize_scalar(lambda w: -out(w)[:, 0].mean(), bounds=(.05, 2), method='bounded', options=dict(xatol=.01)).x
        r = out(w)
        d = (r - base.setdefault(m, r))[:, 0]
        print(f'{v:10s} {m}: named right {r[:, 1].mean():.1%} +- {r[:, 1].std() / len(r)**.5:.1%} | bits {r[:, 0].mean():.2f} +- {r[:, 0].std() / len(r)**.5:.2f} of {np.log2(G):.2f} | weight {w:.2f} | {len(r)} hidden trials, {np.mean([len(c) for _, c, _ in L]):.0f} open places | bits against the first {d.mean():+.3f} +- {d.std() / len(d)**.5:.3f} | by recording, right: {' / '.join(f'{q[:, 1].mean():.1%}' for q in np.split(r, np.cumsum([len(l) for l, _, _ in L])[:-1]))}, bits: {' / '.join(f'{q[:, 0].mean():.2f}' for q in np.split(r, np.cumsum([len(l) for l, _, _ in L])[:-1]))}')
