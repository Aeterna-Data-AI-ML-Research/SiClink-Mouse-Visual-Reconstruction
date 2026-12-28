"""does the state of the training trials drift towards the state of the Task 1 block? Residuals (trial minus mean of its character) of recording j projected on the shift of the block, by pass and by place inside the pass. 1 = the full shift"""
import sys; sys.path[:0]=['/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2','/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4']
import numpy as np
from dec import T, data, R
from clues6 import CH
from nce import OUT
m=sys.argv[1]; G=2748; p=np.load(T/'pool.npz'); kind=p['kind']; ink=(p['images'].reshape(len(kind),-1)>=128).mean(1); t1=np.load(R/'runs/exp257_t1_clean/t1_order.npz'); rng=np.random.default_rng(0)
j=1; ti=(t1['images'][t1['top'][(0 if m=='mice1' else 4)+j-1]]>=128).reshape(340,-1).mean(1); d=data(m,j,'_r',300,.5,None,False); n=min(len(d['P']),len(kind)); o=np.flatnonzero(kind[:n]<=1); o=o[np.argsort(ink[o])]; like=o[np.clip(np.searchsorted(ink[o],rng.choice(ti,3000))+rng.integers(-15,16,3000),0,len(o)-1)]; dl=d['Q'].mean(0)-d['P'][like].mean(0)
s=d['one'].reshape(G,-1,300); r=(s-s.mean(1,keepdims=True))*np.sqrt(4/3); N=(r.reshape(-1,300).T@r.reshape(-1,300))/len(r)/4; w=np.linalg.solve(N+.02*np.trace(N)/300*np.eye(300),dl); w/=w@dl; pr=r@w
post=np.load(OUT/f'passes_t2_{m}.npz')[f'post{j}']; a,sure=post.argmax(2),post.max(2)>.8; at=np.full((5,G),np.nan); c,k=np.nonzero(sure); at[a[c,k],c]=pr[c,k]
L={}; 
for q,ch in CH: L.setdefault(q,[]).append(ch)
print(f'{m} recording {j}: spread of one trial along the shift {pr.std():.2f} (1 = the whole shift of the block)')
for q in range(5):
    v=np.concatenate([at[q,ch] for ch in L[q]]); b=np.array_split(np.arange(len(v)),8); print(f'   pass {q} ({len(L[q])} chains, longest {max(map(len,L[q]))}): mean {np.nanmean(v):+.3f} +- {np.nanstd(v)/np.isfinite(v).sum()**.5:.3f} | eighths',' '.join(f'{np.nanmean(v[i]):+.2f}' for i in b),f'(+- {np.nanstd(v)/(len(v)/8)**.5:.2f}) | first 60 {np.nanmean(v[:60]):+.2f}, last 60 {np.nanmean(v[-60:]):+.2f}')
