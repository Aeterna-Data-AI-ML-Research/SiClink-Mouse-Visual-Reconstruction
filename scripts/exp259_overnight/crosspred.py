"""EXP259: responses to the 2,748 training characters as predicted by CrossMouse (seeds 0 and 1, both trained on repeats 0-2 only).
writes runs/exp259_overnight/crosspred.npz: {mouse}_{seed} [2748, units * bins], mean over the four sessions.      usage: crosspred.py"""
import sys
import time
from pathlib import Path
import numpy as np
import torch
R = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(R / 'scripts/exp252_neuroclip_t3'))
import v10_blocks as B
import v10_encoder as E
from nc import DEV, OUT, pictures
t0 = time.time()
raw = pictures()[1]
print('pictures', raw.shape)
fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV)
out = {}
for tag in ('0', '1_t1'):
    ck = torch.load(OUT / f'cross_sd{tag}.pt', weights_only=False)
    q = E.V6CrossMouseModel(ck['specs'], in_ch=fe.out_ch, use_sp_resid=True).to(DEV)
    q.load_state_dict(ck['state'])
    q.eval()
    for m in ('mice1', 'mice2'):
        p = [np.asarray(E.predict_v6_tta([q], m, raw, fe, 0., 0., sess_idx=s, per_model_shifts=[tuple(map(float, ck['shifts'][m][s]))], tta=True, device=DEV)) for s in range(4)]
        p = np.stack(p).reshape(4, len(raw), -1)
        out[f'{m}_{tag[0]}'] = p.mean(0).astype('f4')
        print(m, tag, p.shape, 'likeness between sessions', np.corrcoef(p[0].ravel(), p[1].ravel())[0, 1].round(3), f'{time.time()-t0:.0f}s', flush=True)
np.savez(R / 'runs/exp259_overnight/crosspred.npz', **out)
