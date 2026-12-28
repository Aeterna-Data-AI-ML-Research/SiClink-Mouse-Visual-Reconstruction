import sys, time; sys.path.insert(0,'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4')
import numpy as np, torch
from glyphmodel import Move, level, T
dev='mps'; torch.manual_seed(2); M=Move('glyph',dev); rng=np.random.default_rng(0); t0=time.time(); tr=np.load(T/'poolpg5.npz')['images'][:2748]
def center(x):
    o=np.zeros_like(x)
    for i,a in enumerate(x):
        k=a>127
        if k.sum()<60: continue
        r,c=np.flatnonzero(k.any(1)),np.flatnonzero(k.any(0)); o[i]=np.roll(a,(int(round(31.5-(r[0]+r[-1])/2)),int(round(31.5-(c[0]+c[-1])/2))),(0,1))
    return o
u8=lambda x:(x.clamp(0,1)*255).round().byte().cpu().numpy()
def run(z,t,steps=24,b=48): return np.concatenate([u8(M.clean(z[i:i+b],t[i:i+b],steps)) for i in range(0,len(z),b)])
g=np.concatenate([np.load('/tmp/siclink262/gmod/raw.npy'),run(torch.randn(1200,64,64,device=dev),torch.full((1200,),.98,device=dev))]); ink=(g>127).mean((1,2)); X,C=[g],[np.digitize(ink,[.17,.205])]
ti=(tr>127).mean((1,2))
for code,t,pick in ((3,.5,np.arange(2748)),(4,.65,np.arange(2748)),(5,.8,np.arange(2748)),(6,.65,np.flatnonzero(ti<.17)),(7,.8,np.flatnonzero(ti<.17))):
    j=rng.choice(pick,480,replace=len(pick)<480); y=torch.as_tensor(tr[j]/127.5-1,device=dev,dtype=torch.float); tt=torch.full((480,),t,device=dev); a,s=level(tt[:1]); x=run(a*y+s*torch.randn_like(y),tt,16); X.append(x); C.append(np.full(480,code)); d=((x>127)!=(tr[j]>127)).sum((1,2))/np.maximum((tr[j]>127).sum((1,2)),1); print(code,t,'pixels changed, share of the ink',d.mean().round(2),f'{time.time()-t0:.0f}s',flush=True)
X,C=center(np.concatenate(X)),np.concatenate(C); ok=(X>127).sum((1,2))>60; X,C=X[ok],C[ok]; np.savez(T/'poolgm.npz',images=np.concatenate([tr,X]),code=np.r_[np.full(2748,-1),C]); print('per program',np.bincount(C),'ink',[(X[C==k]>127).mean().round(3) for k in range(8)])
