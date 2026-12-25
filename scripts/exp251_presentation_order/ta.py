import numpy as np,sys,os
O=os.path.dirname(os.path.abspath(__file__))+'/'; m=sys.argv[1]
X=[]
for s in range(1,5):
    z=np.load(O+f'train_{m}_{s}.npz'); o=np.argsort(z['y'],kind='stable'); C=z['C'][o]; assert (np.bincount(z['y'])==4).all()
    n,u,_=C.shape; X.append(C.reshape(2748,4,u,25,2).sum(-1).astype(np.float32))   # glyph,rep,unit,10ms
def zs(a): a=np.sqrt(a+.375); a=a-a.mean(0); return a/(a.std(0)+1e-6)
def corr(A,B): # mean over units of across-glyph correlation
    return float((zs(A)*zs(B)).mean(0).mean())
rng=np.random.default_rng(0); P=rng.permutation(2748)
print(m,'window | within-session 2v2 repeats | cross-session 2v2 (same count) | cross-session 4v4 | shuffled 4v4')
for t in range(25):
    if t>9 and t%3: continue
    w=[x[...,t] for x in X]
    wi=np.mean([corr(x[:,[0,1]].sum(1),x[:,[2,3]].sum(1)) for x in w])
    x2=np.mean([corr(w[i][:,[0,1]].sum(1),w[j][:,[2,3]].sum(1)) for i in range(4) for j in range(4) if i!=j])
    x4=np.mean([corr(w[i].sum(1),w[j].sum(1)) for i in range(4) for j in range(i)])
    sh=np.mean([corr(w[i].sum(1),w[j].sum(1)[P]) for i in range(4) for j in range(i)])
    print(f'{t*10:3d}-{t*10+10:3d}ms {wi:+.4f} {x2:+.4f} {x4:+.4f} {sh:+.4f}')
