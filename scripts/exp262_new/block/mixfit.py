"""likeli.py gives the mean log likelihood of the real shapes under every recipe. For a MIXTURE of recipes with shares w this profile is sum_k w_k C[k] (C[k] = profile of simulated shapes of recipe k), so shares >= 0 with sum 1 follow from least squares, both mice together.
Checks: simulated mixtures come back? size of the rest against that of simulated blocks of 300? a truth that is NOT among the recipes (left out) as yardstick for "none fits". DIAGNOSIS on this computer, nothing is fed back.   usage: mixfit.py"""
import numpy as np
from scipy.optimize import nnls
Z={m:np.load(f'/tmp/siclink262/gmod/likeli_{m}.npz') for m in('mice1','mice2')}; K=[k for k in Z['mice1']['K'] if k in set(Z['mice2']['K'])]; ix={m:[list(Z[m]['K']).index(k) for k in K] for m in Z}
C={m:Z[m]['C'][np.ix_(ix[m],ix[m])] for m in Z}; R={m:Z[m]['R'][:,ix[m]] for m in Z}; sd={m:np.sqrt(np.median(R[m].var(0))/300) for m in Z}
def fit(p,out=()):
    """shares, rest per mouse (root mean square, nats per shape); the recipes in out are not allowed"""
    ok=[i for i in range(len(K)) if i not in out]; A=np.concatenate([np.c_[C[m][ok].T-0]/1. for m in Z]); y=np.concatenate([p[m] for m in Z]); w,_=nnls(np.r_[A,1e3*np.ones((1,len(ok)))],np.r_[y,1e3]); r=A@w-y; n=len(K); W=np.zeros(n); W[ok]=w; return W,[np.sqrt((r[:n]**2).mean()),np.sqrt((r[n:]**2).mean())]
real={m:R[m].mean(0) for m in Z}; w,r=fit(real); o=np.argsort(-w)
print(f'{len(K)} recipes. REAL: rest {r[0]:.2f} / {r[1]:.2f} nats per shape (chance error of a mean over 300 shapes about {sd["mice1"]:.2f} / {sd["mice2"]:.2f})'); [print(f'   {100*w[i]:5.1f}%  {K[i]}') for i in o[:12] if w[i]>.005]
one=[(np.sqrt(np.mean([((C[m][k]-real[m])**2).mean() for m in Z])),K[k]) for k in range(len(K))]; print('   single recipes, rest:',' | '.join(f'{n} {a:.2f}' for a,n in sorted(one)[:6]))
h=np.random.default_rng(0); W=[fit({m:R[m][h.integers(0,300,300)].mean(0) for m in Z})[0] for _ in range(40)]; s=np.std(W,0); print('   error of the shares (drawn again):',' | '.join(f'{K[i]} {100*w[i]:.0f} +- {100*s[i]:.0f}' for i in o[:8]))
# simulated: noise of the profile as in the real block (rows of R drawn again, centred)
def noisy(p): return {m:p[m]+(R[m][h.integers(0,300,300)].mean(0)-real[m]) for m in Z}
e,rr,ee,lo=[],[],[],[]
for t in range(60):
    k=h.choice(len(K),3,replace=False); v=h.dirichlet(np.ones(3)); p={m:v@C[m][k] for m in Z}; W1,r1=fit(noisy(p)); e.append(W1[k].sum()); rr.append(r1); W2,r2=fit(noisy(p),set(k)); lo.append(r2)
print(f'simulated mixtures of three: share that comes back on the right three {100*np.mean(e):.0f}%; rest {np.mean(rr,0).round(2)}; with the three left out of the list: rest {np.mean(lo,0).round(2)}, largest tenth {np.quantile(lo,.9,0).round(2)}')
