"""does the shift of a test block follow a rule that carries over to other neurons? Recordings 1 to 4 of both mice, Task 1 block (truth known), no response model: shift = mean of the block - mean of training characters matched in ink.
Rule from per-neuron, per-time features of the TRAINING mean (its own mean response, its rate, its time course, the drift between ... ), learned on one mouse, judged on the other. Only Tasks 1 to 3"""
import sys; sys.path[:0]=['/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp256_order_v2','/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp260_task4']
import numpy as np
from dec import T, R
from clues6 import counts
def load(m,j):
    nu={'mice1':134,'mice2':78}[m]; x,tg=counts(f'train/{m}/session{j}.npz',nu,12); y,_=counts(f'test/task1/{m}/session{j}.npz',nu,12); g=lambda z:z
    return dict(tr=g(x[np.argsort(tg,kind='stable')]).reshape(2748,4,-1),te=g(y).reshape(340,20,-1))
t1=np.load(R/'runs/exp257_t1_clean/t1_order.npz'); ink=(np.load(T/'pool.npz')['images'][:2748].reshape(2748,-1)>=128).mean(1); o=np.argsort(ink); S,F={},{}
for a,m in enumerate(('mice1','mice2')):
    for j in range(1,5):
        f=load(m,j); tr,te=f['tr'].astype('f8'),f['te'].astype('f8'); ti=(t1['images'][t1['top'][4*a+j-1]]>=128).reshape(340,-1).mean(1); i=o[np.searchsorted(ink[o],np.repeat(ti,8)).clip(4,2743)+np.tile(np.arange(-4,4),340)]
        mu=tr.mean((0,1)); d=te.mean((0,1))-tr.mean(1)[i].mean(0); nv=((tr-tr.mean(1,keepdims=True))**2).sum((0,1))/(len(tr)*(tr.shape[1]-1)); M=mu.reshape(-1,12); D=d.reshape(-1,12); sd=np.sqrt(nv+1e-3).reshape(-1,12)
        sg=np.sqrt((tr.mean(1).var(0)-nv/tr.shape[1]).clip(0)).reshape(-1,12); tm=np.eye(12)[None].repeat(len(M),0)
        X=np.concatenate([M[:,:,None],np.repeat(M.mean(1)[:,None,None],12,1),sg[:,:,None],np.repeat(sg.mean(1)[:,None,None],12,1),sd[:,:,None],tm*sd[:,:,None],tm*M.mean(1)[:,None,None]],2); S[m,j]=(D/sd).ravel(); F[m,j]=(X/sd[:,:,None]).reshape(-1,X.shape[2])
        hv=[(te[:,k].mean((0,1))-te.mean((0,1)))/np.sqrt(nv) for k in (slice(0,10),slice(10,20))]; print(f'{m} recording {j}: shift, root mean square {np.sqrt((S[m,j]**2).mean()):.3f} of the noise of one trial (a mean of 6,800 trials has .012); overall {(D/sd).mean():+.3f}; gain on the mean response {(D*M/nv.reshape(-1,12)).sum()/(M*M/nv.reshape(-1,12)).sum():+.4f}',flush=True)
for m in ('mice1','mice2'): C=np.corrcoef([S[m,j] for j in range(1,5)]); print(m,'the same neurons, correlation of the shift between recordings',C[np.triu_indices(4,1)].round(2))
def r2(a,b,nf=None,lam=1e-2):
    X=np.concatenate([F[k] for k in a]); y=np.concatenate([S[k] for k in a]); s=X.std(0)+1e-9; A=X/s; w=np.linalg.solve(A.T@A+lam*len(A)*np.eye(A.shape[1]),A.T@y); return [1-((S[k]-F[k]/s@w)**2).sum()/(S[k]**2).sum() for k in b]
for x,y in (('mice1','mice2'),('mice2','mice1')):
    for lam in (.01,.1,1.): print(f'rule learned on {x}, share of the shift explained in {y}, recordings 1 to 4 (penalty {lam}):',np.round(r2([(x,j) for j in range(1,5)],[(y,j) for j in range(1,5)],lam=lam),3))
for m in ('mice1','mice2'): print(f'{m}: rule from three recordings of the same mouse, judged on the fourth:',np.round([r2([(m,i) for i in range(1,5) if i!=j],[(m,j)],lam=.1)[0] for j in range(1,5)],3))
