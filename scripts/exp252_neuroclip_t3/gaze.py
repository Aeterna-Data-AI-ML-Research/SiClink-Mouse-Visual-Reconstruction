"""EXP252: estimate each session's gaze (retinal image) shift from repeats 0-2 only.

A ridge model of time-averaged responses is fit on session a (half the glyphs). The image shift that best predicts
session b on the other half estimates shift_b - shift_a. Twelve ordered pairs overdetermine four sessions.
"""
import json, sys, time
import numpy as np, torch, torch.nn.functional as F
from nc import B, OUT, N, DEV, build, pictures
_, raw = pictures(); x = torch.as_tensor(raw, device=DEV)
fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV)
g = np.random.default_rng(0).permutation(N); tr, te = g[:N//2], g[N//2:N//2+700]
@torch.inference_mode()
def feat(ix, dy=0., dx=0.):
    out = []
    for a in range(0, len(ix), 256):
        q = B.warp_raw_bicubic(x[torch.as_tensor(ix[a:a+256], device=DEV)], torch.tensor(float(dy), device=DEV), torch.tensor(float(dx), device=DEV))
        out.append(F.avg_pool2d(F.avg_pool2d(fe(q), 5, 2, 2), 2).flatten(1))
    return torch.cat(out)
res = {}
f0 = feat(tr); mu = f0.mean(0)
SCALE = sys.argv[1] if len(sys.argv) > 1 else 'channel'
sd = f0.std(0).clamp_min(1e-3)
if SCALE == 'channel':     # one scale per feature channel: per-pixel scaling makes near-empty borders explode when images move
    c = sd.view(fe.out_ch, -1); sd = c.square().mean(1, keepdim=True).sqrt().expand_as(c).reshape(-1)
z = ((f0 - mu) / sd).cpu().double()
K = z @ z.T; lam = .3 * K.trace() / len(K)
TRUE = np.array([[0, -4], [2, -1], [-2, 3], [0, 2]], 'f4')   # planted shifts for the positive control
for m in ('mice1', 'mice2', 'control'):
    t0 = time.time(); 
    if m == 'control':       # real mouse 1 session 1 model, planted shifts, noise matched to the real same-session r
        P = np.stack([((torch.cat([feat(tr, *t), feat(te, *t)]) - mu) / sd @ W1).cpu().numpy() for t in TRUE])
        P = (P - P.mean(1, keepdims=True)) / P.std(1, keepdims=True); Y = np.zeros((4, N, P.shape[2]), 'f4')
        Y[:, np.r_[tr, te]] = P + np.random.default_rng(1).normal(size=P.shape) * 2
    else:
        Y = build(m)['Xtr'][:, :, :, 0].mean((2, 4))            # session, glyph, unit
    W = [(z.T @ torch.linalg.solve(K + lam * torch.eye(len(K)), torch.as_tensor(Y[s][tr]).double())).float().to(DEV) for s in range(4)]
    if m == 'mice1': W1 = W[0]
    T = [torch.as_tensor(Y[s][te], device=DEV) for s in range(4)]
    def r(dy, dx):
        q = (feat(te, dy, dx) - mu) / sd; out = np.zeros((4, 4))
        for a in range(4):
            p = q @ W[a]; p = p - p.mean(0)
            for b in range(4):
                t = T[b] - T[b].mean(0); out[a, b] = float((p * t).sum() / (p.norm() * t.norm()))
        return out
    ax = np.arange(-8, 9, 2); G = np.stack([[r(dy, dx) for dx in ax] for dy in ax])
    D = np.zeros((4, 4, 2)); gain = np.zeros((4, 4))
    for a in range(4):
        for b in range(4):
            M = G[:, :, a, b]; i, j = np.unravel_index(M.argmax(), M.shape); gain[a, b] = M.max() - M[4, 4]
            sub = lambda v, k: 0 if k in (0, len(ax)-1) else .5 * (v[k-1] - v[k+1]) / (v[k-1] - 2 * v[k] + v[k+1])
            D[a, b] = ax[i] + 2 * sub(M[:, j], i), ax[j] + 2 * sub(M[i], j)
    sh = np.array([(D[:, b] - D[b, :]).mean(0) / 2 for b in range(4)]); sh -= sh.mean(0)
    err = np.array([D[a, b] - (sh[b] - sh[a]) for a in range(4) for b in range(4) if a != b])
    print(m, 'shifts (down,right) px', sh.round(1).tolist(), '| pair disagreement rms', (err**2).mean()**.5.__float__(), f'{time.time()-t0:.0f}s')
    print('  same-session peak', [D[a, a].round(1).tolist() for a in range(4)])
    o = ~np.eye(4, dtype=bool); print('  cross-session r: no shift', G[4, 4][o].mean().round(4), 'best shift', (G[4, 4] + gain)[o].mean().round(4), 'same session', np.diag(G[4, 4]).mean().round(4), flush=True)
    if m == 'control': print('  planted', (TRUE - TRUE.mean(0)).round(2).tolist())
    else: res[m] = sh.round(3).tolist()
if SCALE == 'channel': (OUT / 'shifts.json').write_text(json.dumps(res))
