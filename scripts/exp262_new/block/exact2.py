"""exact.py again with a common shift of the test block allowed for: share of shapes whose best candidate stands more than 4 nats above the best clearly different one, before and after the shift is estimated (rounds of: believed pictures -> mean rest -> shift).
Yardsticks: 300 simulated shapes with the truth in the list / struck out, without shift and with a shift of the size seen in the Task 1 block (28 / 45 squared, random direction). DIAGNOSIS only, nothing is fed back.      usage: exact2.py mouse"""
import sys, time; sys.path.insert(0,'/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/exp262_new')
import numpy as np
from diag import load
m=sys.argv[1]; t0=time.time(); d=load(m); P,q,ink,lab,fam=np.asarray(d['P']),d['q'].astype('f4'),d['ink'],d['lab'],d['fam']; n2=(P**2).sum(1); rng=np.random.default_rng(1); size={'mice1':28.,'mice2':45.}[m]
def run(q,ban=None,rounds=0,temp=3.5,near=3.):
    s=np.zeros(300,'f4')
    for k in range(rounds+1):
        e=(q-s)@P.T-.5*n2
        if ban is not None:
            for i,b in enumerate(ban): e[i,b]=-1e9
        if k<rounds: w=np.exp((e-e.max(1,keepdims=True))/temp); w/=w.sum(1,keepdims=True); s=(q-w@P).mean(0)*len(q)/(len(q)+30.)
    b=e.argmax(1); mg=np.empty(len(q)); mis=((q-s-P[b])**2).sum(1)/300
    for i in range(len(q)):
        t=np.argpartition(-e[i],3000)[:3000]; t=t[((P[t]-P[b[i]])**2).sum(1)>near]; mg[i]=e[i,b[i]]-(e[i,t].max() if len(t) else np.nan)
    return (mg>4).mean(),np.nanmedian(mg),mis.mean(),s,b
print(f'{m}: {len(P)} candidates, near-copies: predicted responses closer than 3',flush=True)
def say(n,q,ban=None,true=None,sh=None):
    o=[]
    for r in (0,8): f,md,mi,s,b=run(q,ban,r); o.append(f'margin > 4: {100*f:4.1f}%, median {md:.2f}, misfit {mi:.2f}'+(f', truth or near-copy on top {100*np.mean([((P[x]-P[y])**2).sum()<3 for x,y in zip(b,true)]):.0f}%' if true is not None else '')+(f', shift found {(s**2).sum():.1f}' if r else '')+(f' (true {(sh**2).sum():.0f}, left {((s-sh)**2).sum():.1f})' if r and sh is not None else ''))
    print(f'  {n:42s} as it is: {o[0]} | shift estimated: {o[1]}   [{time.time()-t0:.0f}s]',flush=True)
c=np.flatnonzero((ink>.13)&(ink<.19)&np.isin(lab,[1,fam.index('rare')])); t=rng.choice(c,300,replace=False); z=rng.normal(size=(300,300)).astype('f4'); v=rng.normal(size=300).astype('f4'); v*=np.sqrt(size/(v**2).sum()); ban=[np.flatnonzero(((P-P[i])**2).sum(1)<6) for i in t[:300]] if False else None
say('REAL shapes',q); say('simulated, truth in the list',P[t]+z,true=t); say('simulated, truth in the list, block shift',P[t]+z+v,true=t,sh=v)
bn=[]; 
for i in range(0,300,50): D=n2[t[i:i+50]][:,None]+n2[None]-2*P[t[i:i+50]]@P.T; bn+=[np.flatnonzero(x<6) for x in D]
say('simulated, truth struck out',P[t]+z,ban=bn); say('simulated, truth struck out, block shift',P[t]+z+v,ban=bn,sh=v)
