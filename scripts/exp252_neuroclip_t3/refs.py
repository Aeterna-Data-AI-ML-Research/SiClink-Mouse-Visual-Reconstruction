"""EXP252: matched Task 3 references (exp70 and EXP243), repeat 3 queries. Run from the main checkout."""
import numpy as np
from siclink.exp121_core.common import fold_ctx
from pathlib import Path
c=[fold_ctx(f) for f in (0,1)]
for f in (0,1):print(f,c[f]['train_sessions'],c[f]['heldout_session'],len(c[f]['ids']),len(c[f]['unseen']))
print('ids overlap',len(set(c[0]['ids'])&set(c[1]['ids'])))
z=np.load('runs/exp241_245/243_outer_f0_mice1_0.npz')
for k in z.files:print(k,z[k].shape,z[k].dtype,z[k].ravel()[:3])
for sp in('ship','ref'):print(sp,*[Path(f'.cache_tmp/exp216_220/{t}_{sp}_f0_mice1_s0.npy').exists() for t in('outer','inner')])
for n,g,k in (('70','exp236_240/70_outer_f{}_{}_s{}.npz','base'),('243','exp241_245/243_outer_f{}_{}_{}.npz','score')):
  v=np.array([np.load('runs/'+g.format(f,m,j))[k].mean() for f in(0,1) for m in('mice1','mice2') for j in range(3)])
  print('EXP',n,'T3 mean',v.mean(),'fold x mouse',v.reshape(2,2,3).mean(2).round(3).tolist())
for sp in('ship','ref'):print('top1',sp,np.mean([(np.load(f'.cache_tmp/exp216_220/outer_{sp}_f0_{m}_s0.npy').argmax(1)==np.arange(2408)).mean() for m in('mice1','mice2')]))
