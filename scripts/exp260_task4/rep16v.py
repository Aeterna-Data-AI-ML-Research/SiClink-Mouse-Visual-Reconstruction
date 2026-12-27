"""EXP262: the wide practice set (widepool2.py, poolv.npz) for the 16-repeat check: predictions of r{part} for recordings 1-4 for the 24 further families, after those of rep16b.py for the old set. Both mice at once.
writes e_{mouse}_7_Z{part}V.npz      usage: rep16v.py part,part,..."""
import sys, time
import numpy as np
import torch
from resp import T, dev, E, B
t0 = time.time()
n0 = len(np.load(T / 'pool.npz')['kind'])
p = np.load(T / 'poolv.npz')
assert (p['images'][:n0:997] == np.load(T / 'pool.npz')['images'][::997]).all()
img = p['images'][n0:]
for k in [int(x) for x in sys.argv[1].split(',')]:
    fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(dev)
    wt = torch.load(T / f'core_r{k}.pt')
    q = E.V6CrossMouseModel({'mice1': (134, 12, 4), 'mice2': (78, 12, 4), 'm16': (125, 12, 1), 'm26': (68, 12, 1)}, in_ch=fe.out_ch, use_sp_resid=True, fine_ch=wt['readouts.m16.fine_w'].shape[1],
                            core_ch=wt['readouts.m16.feat_w'].shape[1], temp_rank=wt['readouts.m16.feat_w'].shape[2]).to(dev)
    q.load_state_dict({a: b.to(dev) for a, b in wt.items()})
    q.eval()
    o = {'mice1': [], 'mice2': []}
    with torch.no_grad():
        for i in range(0, len(img), 512):
            a, b = q.core(fe((torch.as_tensor(img[i:i + 512], device=dev).float() / 255)[:, None]))
            for m in o:
                o[m].append((sum(q.readouts[m].forward_single(a, b, sess_idx=s) for s in range(4)).flatten(1) / 4).cpu().numpy())
    for m, v in o.items():
        z = np.load(T / f'e_{m}_7_Z{k}.npz')
        P = np.concatenate([z['pred'].astype('f4')] + v).astype('f4')
        assert len(P) == len(p['kind']) and np.isfinite(P).all()
        np.savez(T / f'e_{m}_7_Z{k}V.npz', pred=P, held=z['held'], W=z['W'])
    print(f'part {k}: {len(img)} further images | {time.time() - t0:.0f}s', flush=True)
