"""Conditional likelihood on union, grouped fit/select/evaluate rotation."""
from scripts.exp217_rank import *
from scipy.optimize import minimize
G=[0,.25,.5,.75,1.]
def clean_design(split,block):
    ix,keep,x,p=design(split,block)
    # Relative log scores add row constants to existing logits.
    return ix,keep,x[:,:,[0,1,2,3,7,8,9,10,11,12,13]],p

def trainlist(episodes,allowed):
    # Condition on the target being in the union. Every unique negative participates.
    xs=[];masks=[];cols=[]
    for ix,valid,x,p in episodes:
        match=valid & (ix==np.arange(N)[:,None])
        pick=allowed & match.any(1)
        xs.append(x[pick]); masks.append(valid[pick]); cols.append(match[pick].argmax(1))
    x=np.concatenate(xs); mask=np.vstack(masks); col=np.concatenate(cols)
    x-=x[np.arange(len(x)),col][:,None,:]
    scale=np.sqrt((x[mask]**2).mean(0)).clip(.05)
    x/=scale
    def obj(w):
        l=x@w.astype('f')
        l[~mask]=-np.inf
        logz=logsumexp(l,axis=1)
        prob=np.exp(l-logz[:,None])
        grad=np.einsum('ijk,ij->k',x,prob,dtype='d')/len(x)
        return float(logz.mean(dtype='d')+.0005*w@w),grad+.001*w
    result=minimize(obj,np.zeros(x.shape[2]),jac=True,method='L-BFGS-B',options={'maxiter':150,'ftol':1e-8,'gtol':.00005})
    assert result.success
    return (result.x/scale).tolist()
def one(f,m,score):
    ids=e.load_fold_ids(f).seen
    u=d.util_t3(f)
    group=np.full(N,-1)
    idx=rows(f,m)
    group[np.random.default_rng(21703).permutation(idx)]=np.arange(len(idx))%3
    episodes=[clean_design('inner',(f,m,j)) for j in range(3)]
    rotations=[]
    for g in range(3):
        file=O/f'clean_list_{f}_{m}_{g}.json'
        if file.exists():
            rotations.append(json.loads(file.read_text()))
            continue
        w=trainlist(episodes,group==g)
        sel=np.where(group==(g+1)%3)[0]
        test=np.where(group==(g+2)%3)[0]
        def actions(episode,which):
            ix,v,x,p=episode
            pp=p[which]
            y=rescore(ix[which],v[which],x[which],pp,w)
            a,b=pp@u.T,y@u.T
            return a,b
        def delta(a,b,which,weights):
            preds=ids[np.stack([((1-t)*a+t*b).argmax(1) for t in weights])]
            ref=np.broadcast_to(ids[a.argmax(1)],preds.shape)
            truth=np.broadcast_to(ids[which],preds.shape)
            changed=preds!=ref
            out=np.zeros(preds.shape)
            if changed.any():out[changed]=score(preds[changed],truth[changed])-score(ref[changed],truth[changed])
            return out
        vals=np.mean([delta(*actions(ep,sel),sel,G) for ep in episodes],axis=(0,2))
        pick=G[int(vals.argmax())]
        testgain=float(np.mean([delta(*actions(ep,test),test,[pick]) for ep in episodes])) if pick else 0.
        rotations.append(dict(inner=vals.tolist(),pick=pick,nested=testgain))
        d.write(file,rotations[-1])
        print(f,m,g,rotations[-1],flush=True)
    weight=G[int(np.mean([r['inner'] for r in rotations],0).argmax())]
    return dict(weight=weight,coef=trainlist(episodes,group>=0),rotation=rotations)
def fit_list(f):
    ans={}
    with get_context('spawn').Pool(4) as pool:
        s=scorer(f,pool)
        for m in mice:
            path=O/f'clean_list_{f}_{m}.json'
            if not path.exists(): d.write(path,one(f,m,s))
            ans[m]=json.loads(path.read_text())
    return ans
def pred_list(block,params):
    ix,v,x,p=clean_design('outer',block)
    rule=params[block[1]]
    new=rescore(ix,v,x,p,rule['coef'])
    t=rule['weight']
    return dict(cleanCV=pos((1-t)*p+t*new),cleanFixed=pos(.75*p+.25*new))
if __name__=='__main__':
    evaluate('217c',['cleanCV','cleanFixed'],'cleanCV',fit_list,pred_list)
    extra={'historical_exp70_to_EXP215':json.loads((O/'extra217.json').read_text()),'additional_test':{}}
    for f in (0,1):
        ref=cat([reference(f,m) for m in mice])
        new=cat([load('cleanCV',f,m) for m in mice])
        other=cat([load('rankFixed',f,m) for m in mice])
        dif=new['score']-ref['score']
        extra['additional_test'][f]=dict(versus_fixed_logistic=compare(new,other),better=int((dif>0).sum()),worse=int((dif<0).sum()),unchanged=int((dif==0).sum()))
    d.write(O/'extra217c.json',extra)
