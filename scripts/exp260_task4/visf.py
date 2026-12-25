"""EXP260: features of all practice images from the vision model of EXP252 (CrossMouse, seed 0: trained on the training characters only).
writes /tmp/siclink260/vis0.npz: a = predicted responses of the units of both mice, mean over recordings 1-4 [images, 2544]; b = the coarse feature maps, 128 x 8 x 8 -> 1,500 random projections;
c = the fine maps, 64 x 16 x 16 -> 1,500 random projections      usage: visf.py"""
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
img = np.load(T / 'pool.npz')['images']
ck = torch.load(R / 'runs/exp252_neuroclip_t3/cross_sd0.pt', weights_only=False)
fe = B.DifferentiableGaborDoG(gabor_scales=2, use_dog=True).to(DEV)
q = E.V6CrossMouseModel(ck['specs'], in_ch=fe.out_ch, use_sp_resid=True).to(DEV)
q.load_state_dict(ck['state'])
q.eval()
torch.manual_seed(0)
P1, P2 = torch.randn(128 * 64, 1500, device=DEV) / 1500**.5, torch.randn(64 * 256, 1500, device=DEV) / 1500**.5
F = torch.nn.functional
o = [[], [], []]
with torch.no_grad():
    for i in range(0, len(img), 256):
        x = torch.as_tensor(img[i:i + 256].astype('f4') / 255, device=DEV)[:, None]
        f32, f16 = q.core(fe(x))
        a = [sum(q.readouts[m].forward_single(f32, f16, sess_idx=s) for s in range(4)).flatten(1) / 4 for m in ('mice1', 'mice2')]
        o[0].append(torch.cat(a, 1).cpu().numpy().astype('f4'))
        o[1].append((F.avg_pool2d(f16.reshape(len(x), 128, 16, 16), 2).flatten(1) @ P1).cpu().numpy().astype('f4'))
        o[2].append((F.avg_pool2d(f32, 2).flatten(1) @ P2).cpu().numpy().astype('f4'))
np.savez(T / 'vis0.npz', a=np.concatenate(o[0]), b=np.concatenate(o[1]), c=np.concatenate(o[2]))
print('done', [sum(map(len, v)) for v in o], f'| {time.time() - t0:.0f}s')
