"""which recipe makes the 300 real shapes most likely? For every sort / program with at least 240 samples: sum over the shapes of log mean exp(evidence / temp) over its samples (equal numbers), relative to ordinary characters with the same strokes.
Power: 300 simulated shapes from the OTHER half of the samples of every recipe: does the right recipe win, and by how much? Real shapes with the small block shift taken out. DIAGNOSIS on this computer, nothing is fed back.   usage: likeli.py mouse [temp]"""
import sys; m=sys.argv[1]; TP=float(sys.argv[2]) if len(sys.argv)>2 else 1.; H='/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp262_new/'; sys.path[:0]=[H,H+'../exp260_task4',H+'block']
sys.argv=['mixdiag.py',m,'poolpg:_pg:programs','poolpg2:_pg2:programs2','poolpg3:_pg3:programs3','poolpg4:_pg4:programs4','poolpg5:_pg5:programs5','poolgm:_gm:programsG','poolgh:_gh:programsH']
src=open(H+'mixdiag.py').read(); src=src[:src.index('K = list(G); S =')]; exec(src)
from scipy.special import logsumexp
q=q-np.load(f'/tmp/siclink262/gmod/s6_{m}.npy'); r=np.random.default_rng(0); n=120; K=[k for k in G if len(G[k])>=2*n]; A,B=[],[]
for k in K: x=np.asarray(G[k]); i=r.permutation(len(x)); A.append(x[i[:n]]); B.append(x[i[n:2*n]])
A=np.stack(A).astype('f4'); B=np.stack(B).astype('f4'); nK=len(K); fa=A.reshape(-1,300); a2=.5*(fa**2).sum(1)
def L(y): return logsumexp(((y@fa.T-a2)/TP).reshape(len(y),nK,n),2)-np.log(n)        # [shapes, recipes]
base=K.index('chars same strokes'); R_=L(q); tot=R_.mean(0); o=np.argsort(-tot); h=[r.permutation(300)[:150] for _ in range(20)]; se=np.std([R_[i].mean(0)-R_[i].mean(0)[base] for i in h],0)/2**.5
C=np.zeros((nK,nK)); 
for k in range(nK): y=np.repeat(B[k],3,0)[:300]; y=y+r.normal(size=y.shape).astype('f4'); C[k]=L(y).mean(0)
win=C.argmax(1)==np.arange(nK); rank=np.array([(C[k]>C[k,k]).sum() for k in range(nK)]); print(f'{m}, temperature {TP}: {nK} recipes, {n} samples each. Simulated: the right recipe comes first in {win.sum()} of {nK}, among the first 5 in {(rank<5).sum()}; lead over ordinary characters when right: median {np.median(np.diag(C)-C[:,base]):.2f} nats per shape')
print('   REAL, nats per shape against ordinary characters with the same strokes:'); [print(f'     {tot[i]-tot[base]:+6.2f} +- {se[i]:.2f}  {K[i]:44s} if it were true: {C[i,i]-C[i,base]:+.2f}, its own level {C[i,i]:.1f} (real {tot[i]:.1f})') for i in o[:14]]
np.savez(f'/tmp/siclink262/gmod/likeli_{m}.npz',K=K,tot=tot-tot[base],C=C,R=R_)
