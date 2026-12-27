"""which temperature does a real test block want (Task 1, recording 1, truth known, 20 trials), against held-out training characters (their 4 trials)? Average believed image against the truth (correlation without the mean image); expected OCF is not computed here"""
import sys; sys.path.insert(0,'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4')
import numpy as np
from dec import T, data, R
m=sys.argv[1]; d=data(m,1,'_r',300,.5,None,False); p=np.load(T/'pool.npz'); n=len(d['P']); X=(p['images'][:n].reshape(n,-1)>=128).astype('f4'); kind=p['kind'][:n]; ink=X.mean(1)
t1=np.load(R/'runs/exp257_t1_clean/t1_order.npz'); tr=(t1['images'][t1['top'][(0 if m=='mice1' else 4)]]>=128).reshape(340,-1).astype('f4'); mi=X[:2748].mean(0); P=d['P']; rng=np.random.default_rng(0)
o=np.flatnonzero(kind<=1); o=o[np.argsort(ink[o])]; like=o[np.clip(np.searchsorted(ink[o],rng.choice(tr.mean(1),3000))+rng.integers(-15,16,3000),0,len(o)-1)]; dl=d['Q'].mean(0)-P[like].mean(0); h=d['held']; TT=(1.,2.,3.5,5.,7.,10.,15.,25.,40.)
def line(name,q,K,truth,ban=None):
    A=np.linalg.inv(d['H']@d['H'].T+np.diag(d['noise']**2/K)); PA=P@A; e=q@PA.T-.5*(PA*P).sum(1)
    if ban is not None:                                             # the true picture itself out of the practice set, as for Task 1
        z=(X-mi); z/=np.linalg.norm(z,axis=1,keepdims=True); t=truth-mi; t/=np.linalg.norm(t,axis=1,keepdims=True); e=np.where(t@z.T>.8,-1e9,e)
    r=[]
    for tt in TT: w=np.exp((e-e.max(1,keepdims=True))/tt); w/=w.sum(1,keepdims=True); pm=w@X; r.append([np.corrcoef(a-mi,b-mi)[0,1] for a,b in zip(pm,truth)])
    r=np.array(r); b=r.mean(1).argmax(); u=r[b]-r[2]; print(f'{m} {name:44s} '+' '.join(f'{a:g}:{v:.3f}' for a,v in zip(TT,r.mean(1)))+f' | best {TT[b]:g}, against 3.5 {u.mean():+.4f} +- {u.std()/len(u)**.5:.4f}',flush=True)
line('Task 1 block, as in use',d['Q'],20,tr); line('Task 1 block, true shift out',d['Q']-dl,20,tr); line('held-out training characters, 4 trials',d['Y'][h],4,X[h],1)
