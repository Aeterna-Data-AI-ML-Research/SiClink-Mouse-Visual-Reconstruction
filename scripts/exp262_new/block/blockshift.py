"""Task 1 block of recording 1 (truth known): does the reading of single shapes get better when a common shift of the block is taken out or allowed for? Practice set = pool.npz without the true pictures.
A: as in use. B: oracle, mean of the block set to the mean of ordinary characters with the same ink. C: test mean - training mean taken out. D: covariance + lam x covariance of single trials (shifts along the directions in which trials vary together; learned from training trials alone)"""
import sys, time; sys.path.insert(0,'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4'); sys.path.insert(0,'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/sources/participant_package_en')
import numpy as np
from dec import T, data, R
from src.ocf.score import score
m=sys.argv[1]; t0=time.time(); rng=np.random.default_rng(0); d=data(m,1,'_r',300,.5,None,False); p=np.load(T/'pool.npz'); n=len(d['P']); kind=p['kind'][:n]; img=p['images'][:n]; X=(img.reshape(n,-1)>=128).astype('f4'); ink=X.mean(1)
t1=np.load(R/'runs/exp257_t1_clean/t1_order.npz'); tr=(t1['images'][t1['top'][(0 if m=='mice1' else 4)]]>=128).reshape(340,-1).astype('f4'); mi=X[:2748].mean(0); Q,P,Y=d['Q'],d['P'],d['Y']; v20=d['noise']**2/20; C0=d['H']@d['H'].T+np.diag(v20)
o=np.flatnonzero(kind<=1); o=o[np.argsort(ink[o])]; like=o[np.clip(np.searchsorted(ink[o],rng.choice(tr.mean(1),3000))+rng.integers(-15,16,3000),0,len(o)-1)]; dl=Q.mean(0)-P[like].mean(0); nv=Q.mean(0)-Y.mean(0)
s=d['one'].astype('f4'); print('single trials',s.shape,flush=True); s=s.reshape(-1,s.shape[-2],300) if s.ndim==3 else s
r=(s-s.mean(1,keepdims=True)).reshape(-1,300); N=r.T@r/(len(r)*(s.shape[1]-1)/s.shape[1]); print(f'shift against right sort: explained by trial covariance: delta N^-1 delta / 300 = {dl@np.linalg.solve(N,dl)/300:.3f}; delta diag^-1 delta / 300 = {(dl**2/np.diag(N)).mean():.3f} (a 20-trial mean .05)',flush=True)
idx=np.arange(0,340,2)
def read(name,q,C,temp=3.5):
    A=np.linalg.inv(C); PA=P@A; e=(q@PA.T-.5*(PA*P).sum(1))/temp; w=np.exp(e-e.max(1,keepdims=True)); w/=w.sum(1,keepdims=True); pm=w@X; c=np.array([np.corrcoef(a-mi,b-mi)[0,1] for a,b in zip(pm,tr)]); b=X[e.argmax(1)]; sc=np.asarray(score(b[idx].reshape(-1,64,64),tr[idx].reshape(-1,64,64),device='cpu',batch_size=32)); return name,c,sc
base=None
for a in (('A as in use',Q,C0),('B oracle shift out',Q-dl,C0),('C test mean - training mean out',Q-nv,C0),*[(f'D lam {l:g}',Q,C0+l*N) for l in (.05,.2,.6)]):
    nme,c,sc=read(*a); base=(c,sc) if base is None else base; u,v=c-base[0],sc-base[1]; print(f'{m} {nme:34s} average image against truth r {c.mean():.4f} ({u.mean():+.4f} +- {u.std()/len(u)**.5:.4f}) | official OCF of the likeliest picture {sc.mean():.2f} ({v.mean():+.2f} +- {v.std()/len(v)**.5:.2f}) | {time.time()-t0:.0f}s',flush=True)
