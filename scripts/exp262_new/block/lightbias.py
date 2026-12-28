"""is the shift a bias of the response model on light pictures (visible in training passes, correctable without any test recording) or a state of the block? Held-out training characters, measured minus predicted, by ink"""
import sys; sys.path.insert(0,'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4')
import numpy as np
from dec import T, data, R
m=sys.argv[1]; p=np.load(T/'pool.npz'); kind=p['kind']; X=(p['images'].reshape(len(kind),-1)>=128); ink=X.mean(1); t1=np.load(R/'runs/exp257_t1_clean/t1_order.npz'); ti=(t1['images'][t1['top'][(0 if m=='mice1' else 4)]]>=128).reshape(340,-1).mean(1); rng=np.random.default_rng(0)
for j,enc,oof in ((1,'_r',False),(6,'_famb','oofu')):
    d=data(m,j,enc,300,.5,None,oof); n=min(len(d['P']),len(kind)); h=d['held']; r=d['Y'][h]-d['P'][h]; C=d['H']@d['H'].T+np.diag(d['noise']**2/20); L=np.linalg.cholesky(np.linalg.inv(C)); rw=r@L
    o=np.flatnonzero(kind[:n]<=1); o=o[np.argsort(ink[o])]; tgt=ti if j==1 else np.full(300,.16)+rng.normal(size=300)*.03; like=o[np.clip(np.searchsorted(ink[o],rng.choice(tgt,3000))+rng.integers(-15,16,3000),0,len(o)-1)]; dl=(d['Q'].mean(0)-d['P'][like].mean(0))@L
    x=ink[h]-ink[h].mean(); per=(rw**2).sum(1).mean(); print(f'{m} recording {j}: {len(h)} held-out characters, ink {ink[h].mean():.3f}; shift of the test block against ordinary characters with its ink: squared {(dl**2).sum():.1f}')
    for q in (.16,.175,.19):
        a=ink[h]<q; b=rw[a].mean(0); chance=per/a.sum(); print(f'   light, ink < {q}: {a.sum()} characters, bias squared {(b**2).sum():.1f} (by chance {chance:.1f}), projection on the shift of the block {b@dl/(dl@dl):+.3f}, chance spread {np.sqrt((rw@dl/(dl@dl)).var()/a.sum()):.3f}')
    s=(rw*x[:,None]).sum(0)/(x**2).sum(); print(f'   slope of the error with ink, carried to the ink of the block ({tgt.mean():.3f}): projection on the shift {s@dl*(tgt.mean()-ink[h].mean())/(dl@dl):+.3f}')
