"""EXP260: a new vision model (architecture of CrossMouse, EXP252) trained from nothing on ten recordings at once: 1-4 of both mice and the new session 6 of both mice.
One pass of the visual part serves all recordings; every recording has its own units (1-4 of a mouse share theirs, with small differences per recording).
Why: the old vision model had seen the responses to ALL training characters in recordings 1-4, so characters 'kept out' of the session 6 fits were not really new to it.
Here the 343 characters of the check (same as in ridge.py, hold=8) are left out of everything. hold=0: all characters, for the final models.
writes /tmp/siclink260/vis_{tag}.npz (features of all practice images, as visf.py), e_{mouse}_6_{tag}.npz (its own predictions), core_{tag}.pt
usage: core.py tag=n0 [epochs=60] [seed=0] [w6=2] [lr=2.5e-3] [bs=64] [wd=1e-4] [hold=8]
against learning the new session by heart: [wd6=] weight decay of its readouts, [resid6=1] 0: no free 16 x 16 maps there, [drop=0] channel dropout, [clean=0] 1: targets of clean.py for session 6; [arch=] rot, plain or dist: another visual part (arch.py)"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
import v10_encoder as E
T, DEV, t0 = Path('/tmp/siclink260'), ('cuda' if torch.cuda.is_available() else 'mps'), time.time()
arg = dict(a.split('=') for a in sys.argv[1:])
tag, epochs, seed, w6, lr, bs, wd, hold = arg['tag'], int(arg.get('epochs', 60)), int(arg.get('seed', 0)), float(arg.get('w6', 2)), float(arg.get('lr', 2.5e-3)), int(arg.get('bs', 64)), float(arg.get('wd', 1e-4)), int(arg.get('hold', 8))
wd6, resid6, drop, clean = float(arg.get('wd6', wd)), int(arg.get('resid6', 1)), float(arg.get('drop', 0)), int(arg.get('clean', 0))
torch.manual_seed(seed)
N = 2748
img = np.load(T / 'pool.npz')['images']
part = int(arg.get('part', 0))                                               # which eighth is left out; 0: the check characters
te = np.array_split(np.random.default_rng(9).permutation(N), 8)[part] if part else np.random.default_rng(9).permutation(N)[:N // 8]                       # the same characters as in enc.py and ridge.py
tr = np.setdiff1d(np.arange(N), te) if hold else np.arange(N)
if 'frac' in arg:                                                            # learning curve: only this share of the characters
    tr = np.sort(np.random.default_rng(5).permutation(tr)[:int(len(tr) * float(arg['frac']))])
rec = [('mice1', s, f'mice1_{s + 1}') for s in range(4)] + [('mice2', s, f'mice2_{s + 1}') for s in range(4)] + [('m16', 0, 'mice1_6'), ('m26', 0, 'mice2_6')]
A, noise, res, reps = {}, {}, {}, {}
for g, s, f in rec:
    y = np.load(T / f'f_{f}.npz')['tr']
    K, D = y.shape[1:]
    a = y.mean(1)
    A[f], reps[f] = a, K
    r = (y - a[:, None]).reshape(-1, D) * np.sqrt(K / (K - 1))
    res.setdefault(g, []).append(r[::2 if g[0] == 'm' and len(g) == 5 else 1])
W = {g: E.compute_whitener(np.concatenate(r), alpha=.45) for g, r in res.items()}
del res
for g, s, f in rec:
    y = np.load(T / f'f_{f}.npz')['tr'][te]
    noise[f] = (((y - y.mean(1, keepdims=True)) @ W[g])**2).sum() / (reps[f] - 1) / reps[f]
fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV)
if arg.get('arch') == 'dist':
    import arch
    fe = arch.Dist(fe).to(DEV)
q = E.V6CrossMouseModel({'mice1': (134, 12, 4), 'mice2': (78, 12, 4), 'm16': (125, 12, 1), 'm26': (68, 12, 1)}, in_ch=fe.out_ch, use_sp_resid=True, fine_ch=int(arg.get('fc', 64)), core_ch=int(arg.get('cc', 128)), temp_rank=int(arg.get('rank', 6))).to(DEV)
if arg.get('arch', 'dist') != 'dist':                                                         # another visual part (arch.py)
    import arch
    fe, q.core = arch.Mean().to(DEV), arch.build(arg['arch'], int(arg.get('fc', 64)), int(arg.get('cc', 128))).to(DEV)
    if arg['arch'] == 'sens' and not int(arg.get('rnd', 0)):                       # rnd=1: the same network from random numbers, as a control
        q.core.load(T / 'generalization_model.pth')
rt = torch.as_tensor(img[:N].astype('f4') / 255, device=DEV)[:, None]
Z = {f: a @ W[g] for (g, s, f), a in zip(rec, A.values())}                    # whitened targets
if clean:
    for f, m in (('mice1_6', 'mice1'), ('mice2_6', 'mice2')):
        c = np.load(T / (f't_{m}_all.npz' if not hold else f't_{m}_p{part}.npz' if part else f't_{m}.npz'))
        assert (c['held'] == te).all()
        z = (c['y'] @ c['V'].T).astype('f4')
        print(f'cleaned targets {f}: relative distance to the measured averages {((z - Z[f])[tr]**2).sum() / ((Z[f][tr] - Z[f][tr].mean(0))**2).sum():.3f}, on the check characters {abs(z - Z[f])[te].max():.4f}')
        Z[f] = z
tA, tW = {f: torch.as_tensor(a, device=DEV) for f, a in Z.items()}, {g: torch.as_tensor(w, device=DEV) for g, w in W.items()}
rf = [v for k, v in q.named_parameters() if any(s in k for s in ('raw_mu', 'raw_sig', 'raw_rho', 'raw_dmu2', 'raw_sig2', 'surr_w'))]
new = [v for g in ('m16', 'm26') for k, v in q.readouts[g].named_parameters() if not any(s in k for s in ('raw_', 'surr_w'))]
if not resid6:
    for g in ('m16', 'm26'):
        q.readouts[g].sp16_resid.requires_grad_(False)
ids = {id(v) for v in rf} | {id(v) for v in new}
pre, slr = (list(q.core.pre.parameters()) if arg.get('arch') == 'sens' else []), float(arg.get('slr', .1))      # pretrained layers: slr times the step size
ids |= {id(v) for v in pre}
opt = torch.optim.AdamW([dict(params=[v for v in q.parameters() if id(v) not in ids], lr=lr, weight_decay=wd), dict(params=rf, lr=3 * lr, weight_decay=0.), dict(params=[v for v in new if v.requires_grad], lr=lr, weight_decay=wd6)] + ([dict(params=pre, lr=slr * lr, weight_decay=wd)] if pre else []))
steps = len(tr) // bs
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, 3 * lr, lr] + ([slr * lr] if pre else []), total_steps=epochs * steps, pct_start=.15)
wr = {f: (w6 if f.endswith('_6') else 1.) for _, _, f in rec}
tw = sum(wr.values())


def held():
    q.eval()
    o = {f: [] for _, _, f in rec}
    with torch.no_grad():
        for i in range(0, len(te), 128):
            a, b = q.core(fe(rt[torch.as_tensor(te[i:i + 128], device=DEV)]))
            for g, s, f in rec:
                o[f].append(q.readouts[g].forward_single(a, b, sess_idx=s).flatten(1).cpu().numpy())
    q.train()
    r = {}
    for g, s, f in rec:
        mu = A[f][tr].mean(0)
        x, p = (A[f][te] - mu) @ W[g], (np.concatenate(o[f]) - mu) @ W[g]
        r[f] = 1 - (((x - p)**2).sum() - noise[f]) / ((x**2).sum() - noise[f])
    return f"new session {r['mice1_6']:.3f} {r['mice2_6']:.3f}, recordings 1-4 mouse 1 {np.mean([r[f'mice1_{i}'] for i in range(1, 5)]):.3f}, mouse 2 {np.mean([r[f'mice2_{i}'] for i in range(1, 5)]):.3f}"


ema, jit = None, int(arg.get('jit', 1))
for e in range(epochs):
    o, tot = np.random.default_rng(1000 * seed + e).permutation(tr), 0.
    for i in range(steps):
        k = torch.as_tensor(o[i * bs:(i + 1) * bs], device=DEV)
        jy, jx = (torch.randint(-jit, jit + 1, (bs,), device=DEV).float() for _ in range(2))
        a, b = q.core(fe(B.warp_raw_bicubic(rt[k], jy, jx)))
        if drop:
            a = torch.nn.functional.dropout2d(a, drop)
            b = b * (torch.rand(len(b), b.shape[1], 1, device=DEV) > drop) / (1 - drop)
        loss = 0.
        for g, s, f in rec:
            y = q.readouts[g].forward_single(a, b, sess_idx=s).flatten(1)
            loss = loss + wr[f] / tw * (y @ tW[g] - tA[f][k]).square().mean() * reps[f]
        loss = loss + sum(m.reg_loss(l2_delta=800. if g[:4] == 'mice' else 0.) for g, m in q.readouts.items()) / 4
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), 2.)
        opt.step()
        sch.step()
        if i % 8 == 0:
            tot += float(loss.detach()) / len(range(0, steps, 8))
        if e >= int(.55 * epochs):
            with torch.no_grad():
                v = [x.detach() for x in q.state_dict().values()]
                ema = [x.clone() for x in v] if ema is None else [x.mul_(.992).add_(y_, alpha=.008) if y_.is_floating_point() else y_.clone() for x, y_ in zip(ema, v)]
    if e % 6 == 5 or e == 0:
        print(f'{tag} pass {e + 1}: loss {tot:.4f}; explained on characters never used: {held()} | {time.time() - t0:.0f}s', flush=True)
q.load_state_dict(dict(zip(q.state_dict().keys(), ema)))
q.eval()
print(f'{tag} averaged weights: {held()} | {time.time() - t0:.0f}s', flush=True)
q.eval()
torch.save({k: v.cpu() for k, v in q.state_dict().items()}, T / f'core_{tag}.pt')
torch.manual_seed(0)
if part or int(arg.get('quick', 0)):
    print(f'done | {time.time() - t0:.0f}s')
    sys.exit()
P1, P2 = torch.randn(128 * 64, 1500, device=DEV) / 1500**.5, torch.randn(64 * 256, 1500, device=DEV) / 1500**.5
F = torch.nn.functional
o, own = [[], [], []], {'m16': [], 'm26': []}
with torch.no_grad():
    for i in range(0, len(img), 256):
        f32, f16 = q.core(fe(torch.as_tensor(img[i:i + 256].astype('f4') / 255, device=DEV)[:, None]))
        a = [sum(q.readouts[m].forward_single(f32, f16, sess_idx=s) for s in range(4)).flatten(1) / 4 for m in ('mice1', 'mice2')]
        o[0].append(torch.cat(a, 1).cpu().numpy())
        o[1].append((F.avg_pool2d(f16.reshape(len(f16), 128, 16, 16), 2).flatten(1) @ P1).cpu().numpy())
        o[2].append((F.avg_pool2d(f32, 2).flatten(1) @ P2).cpu().numpy())
        for g in own:
            own[g].append(q.readouts[g].forward_single(f32, f16, sess_idx=0).flatten(1).cpu().numpy())
np.savez(T / f'vis_{tag}.npz', **{k: np.concatenate(v).astype('f4') for k, v in zip('abc', o)})
for g, m in (('m16', 'mice1'), ('m26', 'mice2')):
    np.savez(T / f'e_{m}_6_{tag}.npz', pred=np.concatenate(own[g]).astype('f4'), held=te if hold else np.zeros(0, int), W=W[g])
print(f'done | {time.time() - t0:.0f}s')
