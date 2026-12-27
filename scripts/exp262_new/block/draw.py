import sys, time; sys.path.insert(0,'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4')
import numpy as np, torch
from glyphmodel import Move, T
n,steps,limit=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); dev='mps'; torch.manual_seed(1); M=Move('glyph',dev); o=[]; t0=time.time(); b=48
while sum(map(len,o))<n and time.time()-t0<limit:
    x=M.clean(torch.randn(b,64,64,device=dev),torch.full((b,),.98,device=dev),steps); o.append((x.clamp(0,1)*255).round().byte().cpu().numpy()); print(sum(map(len,o)),f'{time.time()-t0:.0f}s',flush=True)
x=np.concatenate(o); np.save('/tmp/siclink262/gmod/raw.npy',x); print('ink',np.percentile((x>127).mean((1,2)),[5,25,50,75,95]).round(3))
