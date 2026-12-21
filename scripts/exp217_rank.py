"""Rerank a deduplicated neural union. Keep unlisted mass at its reference value."""
from scripts.exp216_calibration import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
KEYS=['ship','five','ten']
GRID=np.asarray([0.,.125,.25,.5,.75])
def design(split,block):
    sources=[get(split,k,block) for k in KEYS]
    p=get(split,'ref',block)
    r=np.arange(N)[:,None]
    ix=np.concatenate([np.argpartition(-z,99,axis=1)[:,:100] for z in sources],1)
    ix.sort(1)
    keep=np.column_stack([np.ones(N,bool),np.diff(ix,axis=1)>0])
    logs=[np.log(z[r,ix].clip(1e-30)) for z in sources+[p]]
    relative=[a-np.log(z.max(1,keepdims=True).clip(1e-30)) for a,z in zip(logs,sources)]
    a,b,c,ref=logs
    diff=b-c
    h=entropy(p)[:,None]
    x=np.stack([a,b,c,ref,*relative,abs(diff),abs(a-b),abs(a-c),(a-b)*h,(a-c)*h,
                diff*(entropy(sources[1])-entropy(sources[2]))[:,None],
                np.minimum(a,np.maximum(b,c))],2)
    return ix,keep,x,p
def train(xs,ys):
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=250,tol=1e-6))
    model.fit(np.vstack(xs),np.concatenate(ys))
    assert model[1].n_iter_[0]<250
    scale=model[0].scale_
    w=model[1].coef_[0]/scale
    return w.tolist() # row constant drops under softmax
def rescore(ix,keep,x,p,w):
    r=np.arange(len(p))[:,None]
    mass=(p[r,ix]*keep).sum(1)
    logits=x@np.asarray(w,dtype='f')
    logits[~keep]=-np.inf
    new=softmax(logits,axis=1)*mass[:,None]
    result=p.copy()
    ii,jj=np.nonzero(keep)
    result[ii,ix[ii,jj]]=new[ii,jj]
    return pos(result)
def fit_one(f,m):
    rng=np.random.default_rng(21700+10*f+int(m[-1]))
    group=np.full(N,-1)
    idx=rows(f,m)
    group[rng.permutation(idx)]=np.arange(len(idx))%2
    xs=[[],[]];ys=[[],[]]
    episodes=[]
    for j in range(3):
        episode=design('inner',(f,m,j))
        ix,valid,x,p=episode
        truth=(ix==np.arange(N)[:,None])
        mask=valid & (truth | (rng.random(ix.shape)<.07))
        for g in (0,1):
            take=mask&(group[:,None]==g)
            xs[g].append(x[take]);ys[g].append(truth[take])
        episodes.append(episode)
    loss=[]
    for g in (0,1):
        # Hold all queries of the same glyph together across the three days.
        w=train(xs[1-g],ys[1-g])
        select=np.where(group==g)[0]
        for ix,valid,x,p in episodes:
            new=rescore(ix[select],valid[select],x[select],p[select],w)
            a,b=p[select,select],new[np.arange(len(select)),select]
            loss.append(-np.log((1-GRID)*a[:,None]+GRID*b[:,None]).mean(0))
    risk=np.mean(loss,axis=0)
    return dict(nll=risk.tolist(),weight=float(GRID[risk.argmin()]),coef=train(xs[0]+xs[1],ys[0]+ys[1]),groups=[int((group==g).sum()) for g in (0,1)])
def fit_rank(f):
    result={}
    for m in mice:
        dest=O/f'inner217_{f}_{m}.json'
        if not dest.exists():d.write(dest,fit_one(f,m))
        result[m]=json.loads(dest.read_text())
        print(f,m,result[m]['weight'],flush=True)
    return result
def rank(block,config):
    ix,valid,x,p=design('outer',block)
    a=config[block[1]]
    new=rescore(ix,valid,x,p,a['coef'])
    return dict(rankCV=pos((1-a['weight'])*p+a['weight']*new),rankFixed=pos(.75*p+.25*new))
if __name__=='__main__':
    evaluate(217,['rankCV','rankFixed'],'rankCV',fit_rank,rank)
