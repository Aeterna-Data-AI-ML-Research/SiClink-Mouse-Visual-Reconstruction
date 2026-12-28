"""t1floor.py with controls: (a) check characters of the training passes against their own predictions, (b) block mean taken out (both clouds centred), (c) also one gain per block. Recording 1 with Task 1 and recording 6 with the new shapes, the same code"""
import sys; sys.path.insert(0,'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4')
import numpy as np
from dec import T, data, R
m=sys.argv[1]; no=lambda rng,k:rng.normal(size=(k,300)).astype('f4')
sq=lambda a,b:(a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T
def mm(q,x,s0): ker=lambda a,b:sum(np.exp(-sq(a,b)/(f*s0)) for f in (.25,.5,1.,2.))/4; off=lambda k:(k.sum()-np.trace(k))/len(k)/(len(k)-1); return 1e3*(off(ker(q,q))+off(ker(x,x))-2*ker(q,x).mean())
def three(name,q,x):
    s0=np.median(sq(q,q)[np.triu_indices(len(q),1)]); qc,xc=q-q.mean(0),x-x.mean(0); g=np.sqrt((qc.var(0).sum()-300)/max(xc.var(0).sum()-300,1e-3)) if qc.var(0).sum()>300 else np.nan
    top=np.argsort(-xc.var(0))[:20]; print(f'   {name:52s} as it is {mm(q,x,s0):6.1f} | means taken out {mm(qc,xc,s0):6.1f} | shift of the mean, squared {((q.mean(0)-x.mean(0))**2).sum():6.1f} | spread beyond noise: block {qc.var(0).sum()-300:6.1f}, pictures {xc.var(0).sum()-300:6.1f}, gain {g:.2f}',flush=True)
p=np.load(T/'pool.npz'); kind=p['kind']; img=p['images']; t1=np.load(R/'runs/exp257_t1_clean/t1_order.npz'); tr=t1['images'][t1['top'][(0 if m=='mice1' else 4)]]; ti=(tr.reshape(340,-1)>127).mean(1)
for j,enc,oof in ((1,'_r',False),(6,'_famb','oofu')):
    rng=np.random.default_rng(0); d=data(m,j,enc,300,.5,None,oof); n=min(len(d['P']),len(kind)); k_=kind[:n]; ink=(img[:n].reshape(n,-1)>127).mean(1)
    Le=lambda K:np.linalg.cholesky(np.linalg.inv(d['H']@d['H'].T+np.diag(d['noise']**2/K))).astype('f4'); L=Le(20); q=d['Q']@L; P=d['P'][:n]@L
    def like(target,kinds,k=1500): c=np.flatnonzero(np.isin(k_,kinds)); o=c[np.argsort(ink[c])]; t=rng.choice(target,k); i=np.searchsorted(ink[o],t)+rng.integers(-15,16,k); return o[i.clip(0,len(o)-1)]
    LK=Le(d['K']); h=d['held']; y=d['Y'][h]@LK; three(f'recording {j}: control, check characters, own pictures',y,np.repeat(d['P'][h]@LK,4,0)+no(rng,4*len(h)))
    tgt=ti if j==1 else np.full(300,.16)+rng.normal(size=300)*.03
    for nm,ks in (('training characters, same ink',[0]),('font characters, same ink',[1]),('cut and joined halves (kind 2), same ink',[2]),('strokes (kind 3), same ink',[3])): i=like(tgt,ks); three(f'recording {j}: test block, {nm}',q,P[i]+no(rng,len(i)))
