"""Posterior temperatures and shared full-fold scoring harness for EXP216-220."""
from scripts.exp216_data import *
from multiprocessing import get_context
from scipy.special import softmax, logsumexp
SEED=21601
T=np.array([.66,.74,.82,.9,.96,1.,1.06,1.15,1.25,1.4,1.65],dtype="f")
def entropy(p): return -(p*np.log(p.clip(1e-30))).sum(1)
def metrics(p):
    assert p.shape==(N,N) and p.min()>0 and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1),1.,atol=2e-5)
    rank=(p>np.diag(p)[:,None]).sum(1)+1
    return dict(rank=rank,nll=-np.log(np.diag(p)),conf=p.max(1),entropy=entropy(p))
def stats(y):
    rank=y['rank']
    c=y['conf']
    top=rank==1
    idx=np.minimum((c*20).astype(int),19)
    ece=np.abs(np.bincount(idx,weights=top.astype(float)-c)).sum()/len(top)
    return dict(R100=float((rank<=100).mean()),top1=float(top.mean()),mrr=float((1/rank).mean()),
                nll=float(y['nll'].mean()),confidence=float(c.mean()),entropy=float(y['entropy'].mean()),ece=float(ece))
def risk(p):
    logs=np.log(p.clip(1e-30))
    return np.stack([logsumexp(logs/t,axis=1)-logs.diagonal()/t for t in T],1)
def partition(p,b):
    return (entropy(p)>b[0]).astype(int)*2+(p.max(1)>b[1]).astype(int)
def fit(f):
    data={}
    allrisk=[]
    for m in mice:
        idx=rows(f,m)
        probs=[get('inner','ref',(f,m,j)) for j in range(3)]
        riskmat=np.concatenate([risk(p)[idx] for p in probs])
        edges=[float(np.median(np.concatenate([fn(p)[idx] for p in probs]))) for fn in (entropy,lambda p:p.max(1))]
        strata=np.concatenate([partition(p,edges)[idx] for p in probs])
        avg=riskmat.mean(0)
        allrisk.append(avg)
        temps=[]
        for b in range(4):
            mask=strata==b
            temps.append(float(T[(riskmat[mask].sum(0)+500*avg).argmin()]))
        data[m]=dict(mouse=float(T[avg.argmin()]),conditional=temps,edges=edges,counts=np.bincount(strata,minlength=4).tolist(),inner_loss=avg.tolist())
    data['global']=float(T[np.mean(allrisk,0).argmin()])
    return data
def power(p,t):
    return pos(softmax(np.log(p.clip(1e-30))/np.asarray(t,dtype="f").reshape(-1,1),axis=1))
def predict(block,cfg):
    f,m,j=block
    p=get('outer','ref',block)
    a=cfg[m]
    bins=partition(p,a['edges'])
    return dict(globalT=power(p,cfg['global']),mouseT=power(p,a['mouse']),
                adaptiveT=power(p,np.asarray(a['conditional'])[bins]))
def resultfile(tag,f,m): return C/f'{tag}_{f}_{m}.npz'
def load(tag,f,m):
    with np.load(resultfile(tag,f,m)) as z: return dict(z)
def cat(xs): return {k:np.concatenate([x[k] for x in xs]) for k in xs[0]}
def reference(f,m):
    z=np.load(e.cache/f'e215multiblend_f{f}_{m}.npz')
    return dict(score=z['score'],pred=z['pred'],truth=z['truth'],**cat([metrics(get("outer","ref",(f,m,j))) for j in range(3)]))
def compare(y,r):
    assert y['score'].size==r['score'].size and len(y['score']) in (7224,14448)
    np.testing.assert_array_equal(y['truth'],r['truth'])
    s=y['score'];b=r['score']
    delta=(s.astype('d')-b)
    hit=y['rank']<=100
    prior=r['rank']<=100
    changes={}
    for name,mask in [('gained',hit&~prior),('lost',prior&~hit),('both',prior&hit),('neither',~prior&~hit)]:
        changes[name]=dict(n=int(mask.sum()),contribution=float(delta[mask].sum()/len(s)),meanDelta=float(delta[mask].mean()) if mask.any() else None,top1=int((mask&(y['rank']==1)).sum()),top10=int((mask&(y['rank']<=10)).sum()),exact=int((mask&(y['pred']==y['truth'])).sum()))
    return dict(rows=len(s),base=float(b.mean()),ocf=float(s.mean()),flips=int((y['pred']!=r['pred']).sum()),
                **d.paired_sample_bootstrap_z(delta.reshape(-1,N).mean(0),np.zeros(N),seed=SEED),
                quality=stats(y),transitions=changes)
def summarize(num,arms,primary):
    report=dict(experiment=num,primary=primary,NO_SUBMIT=True,ALLOW_KAGGLE_SUBMIT=False,folds={})
    for f in (0,1):
        base=[reference(f,m) for m in mice]
        table={'reference':stats(cat(base))}
        for tag in arms:
            candidate=[load(tag,f,m) for m in mice]
            table[tag]={m:compare(a,b) for m,a,b in zip(mice+('pooled',),candidate+[cat(candidate)],base+[cat(base)])}
            r=table[tag]['pooled']
            print(f,tag,r['ocf'],r['delta_mean'],r['z'],flush=True)
        report['folds'][str(f)]=table
    report['gate']=all(x[primary]['pooled']['delta_mean']>=.30 and x[primary]['pooled']['z']>=2.5 for x in report['folds'].values())
    d.write(O/f'exp{num}.json',report)
    return report
def scorer(f,pool):
    s=d.Exact(f,pool)
    s.path=C/f'memo_{f}.npz'
    if s.path.exists():
        with np.load(s.path) as z: s.table[z['i'],z['j']]=z['v']
    return s
def evaluate(num,arms,primary,fit,predict):
    # Only inner training data are passed to each fit. Freeze before readout.
    settings=O/f'freeze{num}.json'
    if not settings.exists():
        d.write(settings,{str(f):fit(f) for f in (0,1)})
    config=json.loads(settings.read_text())
    print("frozen",sha(settings),flush=True)
    with get_context('spawn').Pool(4) as pool:
        for f in (0,1):
            score=scorer(f,pool)
            ids=e.load_fold_ids(f).seen
            u=d.util_t3(f)
            for m in mice:
                if all(resultfile(k,f,m).exists() for k in arms): continue
                bank={k:[] for k in arms}
                for j in range(3):
                    block=(f,m,j)
                    pp=predict(block,config[str(f)])
                    for name in arms:
                        p=pp[name]
                        info=metrics(p)
                        pred=ids[(p@u.T).argmax(1)]
                        bank[name].append(dict(pred=pred,truth=ids,**info))
                for name in arms:
                    dest=resultfile(name,f,m)
                    if dest.exists():continue
                    dat=cat(bank[name])
                    assert len(dat['truth'])==7224
                    dat['score']=score(dat['pred'],dat['truth'])
                    e.save(dest,**dat)
                    print(num,name,f,m,dat['score'].mean(),flush=True)
    summarize(num,arms,primary)
if __name__=='__main__':
    evaluate(216,['globalT','mouseT','adaptiveT'],'adaptiveT',fit,predict)
