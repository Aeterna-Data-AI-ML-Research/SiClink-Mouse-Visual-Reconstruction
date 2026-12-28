"""EXP262: the 16-repeat check (rep16.py) for the characters of part 1 to 7: practice images predicted for recordings 1-4 by r{part}, which never saw that part (one model instead of four).
writes e_{mouse}_7_Z{part}.npz      usage: rep16b.py mouse part,part,..."""
import sys, time
import numpy as np
import torch
from resp import T, dev, E, B
t0, N, m = time.time(), 2748, sys.argv[1]
img, g = np.load(T / 'pool.npz')['images'], {'mice1': 134, 'mice2': 78}
z = np.load(T / f'e_{m}_7_Z.npz')
for k in [int(x) for x in sys.argv[2].split(',')]:
    fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(dev)
    wt = torch.load(T / f'core_r{k}.pt')
    q = E.V6CrossMouseModel({'mice1': (134, 12, 4), 'mice2': (78, 12, 4), 'm16': (125, 12, 1), 'm26': (68, 12, 1)}, in_ch=fe.out_ch, use_sp_resid=True, fine_ch=wt['readouts.m16.fine_w'].shape[1],
                            core_ch=wt['readouts.m16.feat_w'].shape[1], temp_rank=wt['readouts.m16.feat_w'].shape[2]).to(dev)
    q.load_state_dict({a: b.to(dev) for a, b in wt.items()})
    q.eval()
    o = []
    with torch.no_grad():
        for i in range(0, len(img), 512):
            a, b = q.core(fe((torch.as_tensor(img[i:i + 512], device=dev).float() / 255)[:, None]))
            o.append((sum(q.readouts[m].forward_single(a, b, sess_idx=s) for s in range(4)).flatten(1) / 4).cpu().numpy())
    held = np.sort(np.array_split(np.random.default_rng(9).permutation(N), 8)[k])
    np.savez(T / f'e_{m}_7_Z{k}.npz', pred=np.concatenate(o).astype('f4'), held=held, W=z['W'])
    print(f'{m} part {k}: {len(held)} characters | {time.time() - t0:.0f}s', flush=True)
