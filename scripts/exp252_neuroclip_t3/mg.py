"""EXP252: rescore trained NeuroCLIP models allowing small eye movements within a trial (v10's MG49, tau 0.5, prior 0.15).

For each query and glyph, scores over a 7x7 grid of image shifts (+-3 px) are combined by log-sum-exp with a distance prior.
  python mg.py --seeds 0[,1,...] [--transform anscombe] [--full] [--tau .5] [--prior .15]
"""
import argparse, time
import numpy as np, torch, torch.nn.functional as F
import v10_blocks as B
from nc import DEV, N, OUT, build, pictures
a = argparse.ArgumentParser(); a.add_argument('--seeds', default='0'); a.add_argument('--transform', default='anscombe'); a.add_argument('--full', action='store_true')
a.add_argument('--tau', type=float, default=.5); a.add_argument('--prior', type=float, default=.15); a.add_argument('--tag', default=''); a.add_argument('--mice', default='mice1,mice2'); a = a.parse_args()
raw = torch.as_tensor(pictures()[1], device=DEV); fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV)
grid = [(y, x) for y in range(-3, 4) for x in range(-3, 4)]; full = '_full' if a.full else ''
ac = lambda: torch.autocast(torch.device(DEV).type, dtype=torch.bfloat16)
for mouse in a.mice.split(','):
    t0 = time.time(); d = build(mouse, a.transform, a.full); out = np.zeros((4, N, N), 'f4'); ms = []
    for s in a.seeds.split(','):
        ck = torch.load(OUT / f'm_{mouse}_{a.transform}{full}_sd{s}.pt', weights_only=False)
        m = B.NeuroCLIPNet(d['Xtr'].shape[4], 12, 4, in_ch_vis=fe.out_ch).to(DEV); m.load_state_dict(ck['state_dict']); m.eval(); ms.append((m, ck['shifts']))
    with torch.inference_mode():
        for s in range(4):
            X, A = [torch.as_tensor(d[k][s][:, 0], device=DEV) for k in ('Xva', 'Ava')]; zn = []
            for m, sh in ms:
                with ac(): zn.append(torch.cat([m.encode_neural(X[i:i+256], A[i:i+256], sess_idx=s) for i in range(0, N, 256)]).float() * m.logit_scale.exp().clamp(max=50.) / len(ms))
            L = None
            for y, x in grid:
                S = 0
                for (m, sh), z in zip(ms, zn):
                    q = lambda v: torch.tensor(float(v), device=DEV)
                    with ac(): zv = torch.cat([m.encode_visual(fe(B.warp_raw_bicubic(raw[i:i+256], q(sh[s, 0] + y), q(sh[s, 1] + x)))) for i in range(0, N, 256)]).float()
                    S = S + z @ zv.T
                S = S / a.tau - a.prior * (y * y + x * x); L = S if L is None else torch.logaddexp(L, S)
            out[s] = (a.tau * L).cpu().numpy()
    assert np.isfinite(out).all()
    np.save(OUT / f"ll_{mouse}_{a.transform}{full}_mg_sd{a.seeds.replace(',', '-')}{a.tag}.npy", out)
    print(mouse, 'top1', [round(float((q.argmax(1) == np.arange(N)).mean()), 4) for q in out] if not a.full else 'test set', f'{time.time()-t0:.0f}s', flush=True)
