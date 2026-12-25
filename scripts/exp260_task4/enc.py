"""EXP260: image -> response for one recording. The visual part comes from CrossMouse (EXP252, trained on recordings 1-4 of both mice, training characters only),
the part that belongs to the units is learned anew, because session 6 has its own units. For the rehearsal the same is done with one of the recordings 1-4.
One eighth of the training characters is never used, to measure the error of the predictions (hold=8; hold=0 uses all).
Several recordings (mice1_1,mice2_1,mice1_6,mice2_6) are trained together: one visual part, separate units.
writes /tmp/siclink260/e_{mouse}_{recording}{tag}.npz: pred [images of pool.npz, D], held-out characters, and per direction the noise and error figures
usage: enc.py recordings [core=0|1_t1] [epochs=40] [corelr=.1] [seed=0] [tag=]"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
import v10_encoder as E
T = Path('/tmp/siclink260')
arg = dict(a.split('=') for a in sys.argv[2:])
recs = sys.argv[1].split(',')
core, epochs, corelr, seed, tag = arg.get('core', '0'), int(arg.get('epochs', 40)), float(arg.get('corelr', .1)), int(arg.get('seed', 0)), arg.get('tag', '')
hold = int(arg.get('hold', 8))
DEV, t0 = ('cuda' if torch.cuda.is_available() else 'mps'), time.time()
torch.manual_seed(seed)
Ys = {k: np.load(T / f'f_{k}.npz')['tr'] for k in recs}
N = 2748
p = np.load(T / 'pool.npz')
img = (p['images'].astype('f4') / 255)[:, None]                 # as in nc.pictures()[1]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
from nc import pictures
ref = pictures()[1]
print('image format of the vision model', ref.shape, ref.dtype, float(ref.min()), float(ref.max()), 'same as here', float(np.abs(ref.reshape(N, -1) - img[:N].reshape(N, -1)).max()))
img = img.reshape((len(img),) + ref.shape[1:])
Ws = {k: E.compute_whitener((Y - Y.mean(1, keepdims=True)).reshape(-1, Y.shape[2]) * np.sqrt(Y.shape[1] / (Y.shape[1] - 1)), alpha=.45) for k, Y in Ys.items()}
fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV)
ck = torch.load(R / f'runs/exp252_neuroclip_t3/cross_sd{core}.pt', weights_only=False)
q = E.V6CrossMouseModel({k: (Y.shape[2] // 12, 12, 1) for k, Y in Ys.items()}, in_ch=fe.out_ch, use_sp_resid=True)
q.core.load_state_dict({k[5:]: v for k, v in ck['state'].items() if k.startswith('core.')})
q = q.to(DEV)
te = np.random.default_rng(9).permutation(N)[:N // hold] if hold else np.zeros(0, int)
tr = np.setdiff1d(np.arange(N), te)
rt = torch.as_tensor(img[:N], device=DEV)
Yt, Wt = ({k: torch.as_tensor(v, device=DEV) for k, v in d.items()} for d in ({k: Y.mean(1) for k, Y in Ys.items()}, Ws))
rf = [v for k, v in q.readouts.named_parameters() if any(s in k for s in ('raw_mu', 'raw_sig', 'raw_rho', 'raw_dmu2', 'raw_sig2', 'surr_w'))]
ids = {id(v) for v in rf}
oth = [v for v in q.readouts.parameters() if id(v) not in ids]
lr, bs = 2.5e-3, 64
steps = len(tr) // bs
opt = torch.optim.AdamW([dict(params=oth, lr=lr, weight_decay=1e-4), dict(params=rf, lr=3 * lr, weight_decay=0.), dict(params=q.core.parameters(), lr=max(lr * corelr, 1e-9), weight_decay=1e-4)])
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, 3 * lr, max(lr * corelr, 1e-9)], total_steps=epochs * steps, pct_start=.15)


def run(x):
    a, b = q.core(fe(x))
    return {k: q.readouts[k].forward_single(a, b, sess_idx=0).reshape(len(x), -1) for k in recs}


def held():
    q.eval()
    with torch.no_grad():
        o = [{k: v.cpu().numpy() for k, v in run(rt[torch.as_tensor(te[i:i + 128], device=DEV)]).items()} for i in range(0, len(te), 128)]
    q.train()
    out = []
    for k in recs:
        Y, W = Ys[k], Ws[k]
        a, b = (Y[te].mean(1) - Y[tr].mean((0, 1))) @ W, (np.concatenate([x[k] for x in o]) - Y[tr].mean((0, 1))) @ W
        r_ = (Y[te] - Y[te].mean(1, keepdims=True)) @ W
        noise = (r_**2).sum() / (Y.shape[1] - 1) / Y.shape[1]
        out.append(round(float(1 - (((a - b)**2).sum() - noise) / ((a**2).sum() - noise)), 3))
    return out


ema = None
for e in range(epochs):
    q.train()
    if corelr == 0:
        q.core.eval()
    o = np.random.default_rng(100 * seed + e).permutation(tr)
    tot = 0.
    for i in range(steps):
        k = torch.as_tensor(o[i * bs:(i + 1) * bs], device=DEV)
        jy, jx = (torch.randint(-1, 2, (len(k),), device=DEV).float() for _ in range(2))
        y = run(B.warp_raw_bicubic(rt[k], jy, jx))
        loss = sum(((y[n] - Yt[n][k]) @ Wt[n]).square().mean() * Ys[n].shape[1] + q.readouts[n].reg_loss(l2_delta=0.) * float(arg.get('reg', 1)) for n in recs) / len(recs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q.parameters(), 2.)
        opt.step()
        sch.step()
        tot += float(loss.detach())
        if e >= int(.55 * epochs):
            with torch.no_grad():
                s = [v.detach() for v in q.state_dict().values()]
                ema = [v.clone() for v in s] if ema is None else [a.mul_(.99).add_(v, alpha=.01) if v.is_floating_point() else v.clone() for a, v in zip(ema, s)]
    if e % 5 == 4 or e == 0:
        print(f'pass {e + 1}: loss {tot / steps:.4f}' + (f', share of the reachable response explained, unseen characters: {held()}' if hold else '') + f' | {time.time() - t0:.0f}s', flush=True)
q.load_state_dict(dict(zip(q.state_dict().keys(), ema)))
q.eval()
if hold:
    print(f'averaged weights: {held()}', flush=True)
out = {k: np.zeros((len(img), Y.shape[2]), 'f4') for k, Y in Ys.items()}
with torch.no_grad():
    for i in range(0, len(img), 256):
        for k, v in run(torch.as_tensor(img[i:i + 256], device=DEV)).items():
            out[k][i:i + 256] = v.cpu().numpy()
for k in recs:
    np.savez(T / f'e_{k}{tag}.npz', pred=out[k], held=te, W=Ws[k])
torch.save({k: v.cpu() for k, v in q.state_dict().items()}, T / f"enc_{'-'.join(recs)}{tag}.pt")
print(f'done | {time.time() - t0:.0f}s')
