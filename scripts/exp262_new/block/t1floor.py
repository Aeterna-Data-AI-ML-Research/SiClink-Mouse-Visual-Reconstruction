"""how large is the cloud distance of mixdiag.py when the sort of pictures IS right but the pictures were shown in a separate test block? Task 1, recording 1: measured responses of the 340 characters (20 trials) against ordinary characters with the same ink, against others"""
import sys; sys.path.insert(0,'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4')
import numpy as np
from dec import T, data, R
m=sys.argv[1]; rng=np.random.default_rng(0); d=data(m,1,'_r',300,.5,None,False); p=np.load(T/'pool.npz'); kind=p['kind']; img=p['images']; n=len(d['P']); kind=kind[:n]; ink=(img[:n].reshape(n,-1)>127).mean(1); t1=np.load(R/'runs/exp257_t1_clean/t1_order.npz'); tr=t1['images'][t1['top'][(0 if m=='mice1' else 4)]]; ti=(tr.reshape(340,-1)>127).mean(1)
Ct=d['H']@d['H'].T+np.diag(d['noise']**2/20); L=np.linalg.cholesky(np.linalg.inv(Ct)).astype('f4'); q=d['Q']@L; P=d['P']@L; no=lambda k:rng.normal(size=(k,300)).astype('f4')
sq=lambda a,b:(a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T; s0=np.median(sq(q,q)[np.triu_indices(len(q),1)]); ker=lambda x,y:sum(np.exp(-sq(x,y)/(f*s0)) for f in (.25,.5,1.,2.))/4; off=lambda k:(k.sum()-np.trace(k))/len(k)/(len(k)-1)
def dist(q,idx): x=P[idx]+no(len(idx)); return 1e3*(off(ker(q,q))+off(ker(x,x))-2*ker(q,x).mean())
def like(target,kinds,k=1500): c=np.flatnonzero(np.isin(kind,kinds)); o=c[np.argsort(ink[c])]; v=ink[o]; t=rng.choice(target,k); i=np.searchsorted(v,t)+rng.integers(-15,16,k); return o[i.clip(0,len(o)-1)]
print(m,'pictures per kind',np.bincount(kind),'ink of Task 1 truth',ti.mean().round(3),'ink of ordinary',[ink[kind==k].mean().round(3) for k in range(kind.max()+1)])
r=lambda f:np.array([f() for _ in range(4)]); names={0:'training',1:'font'}
for lab,f in (('training characters, same ink as Task 1',lambda:dist(q,like(ti,[0]))),('font characters, same ink',lambda:dist(q,like(ti,[1]))),('training characters, any',lambda:dist(q,rng.choice(np.flatnonzero(kind==0),1500))),('font characters, any',lambda:dist(q,rng.choice(np.flatnonzero(kind==1),1500)))): v=r(f); print(f'   REAL Task 1 block against {lab:44s} {v.mean():6.2f} +- {v.std():.2f}')
for k in range(2,kind.max()+1):
    if (kind==k).sum()>500: print(f'   REAL Task 1 block against kind {k}, same ink {dist(q,like(ti,[k])):6.2f}')
h=[rng.permutation(340)[:170] for _ in range(8)]; i=like(ti,[0,1]); print('   halves of the block against same ink:',np.round([dist(q[a],i) for a in h],1))
