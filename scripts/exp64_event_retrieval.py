"""Single-trial retrieval from spike coincidences and within-cell interspike intervals."""
import json
import numpy as np
from scipy.linalg import solve
from scripts.exp62_research import RUNS, signed_templates, load_paths
from scripts.exp63_task3_retrieval import run as run_retrieval

OUT=RUNS/'exp64_event_retrieval'

def event_stats(path,units):
    with np.load(path) as z:
        ptr=z['trial_ptr']; ts=z['spike_samples']; unit=z['unit_index']; labels=z['target']
        order=np.lexsort((z['sample_ids'].astype(str),labels))
    count=len(ptr)-1
    result=np.zeros((count,units,4,3),dtype='f')
    for i in range(0,count,64):
        end=min(i+64,count); sl=slice(ptr[i],ptr[end])
        trial=np.repeat(np.arange(end-i),np.diff(ptr[i:end+1]))
        cells=unit[sl].astype('int64'); time=ts[sl].astype('int64')
        ms=np.clip(time//30,0,249)
        byunit=np.bincount((trial*units+cells)*250+ms,minlength=(end-i)*units*250).reshape(end-i,units,250)
        c=np.pad(np.cumsum(byunit,axis=2,dtype=np.int32),((0,0),(0,0),(1,0)))
        pop=c.sum(1)
        def neighbors(w):
            a=np.maximum(0,ms-w); b=np.minimum(250,ms+w+1)
            return pop[trial,b]-pop[trial,a]-(c[trial,cells,b]-c[trial,cells,a])
        ref=neighbors(12)
        sync=(neighbors(2)-.2*ref)/np.sqrt(1+.2*ref)
        ix=np.lexsort((time,cells,trial))
        same=(np.diff(trial[ix])==0)&(np.diff(cells[ix])==0)
        burst=np.zeros(len(time));burst[ix[1:]]=same&(np.diff(time[ix])<=180)
        window=np.searchsorted([40,70,110,170,250],ms,side='right')-1
        keep=(window>=0)&(window<4);key=((trial*units+cells)*4+window)[keep]
        for j,w in enumerate([np.ones(len(time)),sync,burst]):
            result[i:end,:,:,j]=np.bincount(key,weights=w[keep],minlength=(end-i)*units*4).reshape(end-i,units,4)
    return result[order].reshape(len(np.unique(labels)),-1,units,4,3)

def score(source,query,j,kernel):
    counts=sum(v[...,0].sum((0,1)) for v in source)
    avg=sum(v[...,1:].sum((0,1)) for v in source)/(counts[...,None]+1e-3)
    def extract(x):
        n=x[...,0]
        y=(x[...,1:]-n[...,None]*avg)/np.sqrt(1+n[...,None])
        return y.reshape(*x.shape[:2],-1)
    fit=[extract(x) for x in source]; q=extract(query)[:,0]
    weight=np.full(len(fit),.4/len(fit));weight[j]+=.6
    means=[];noise=[]
    for x in fit:
        m=x.mean(1);means.append(m-m.mean(0))
        e=(x-m[:,None]).reshape(-1,x.shape[-1]);noise.append(e.T@e/(len(m)*(x.shape[1]-1)))
    m=np.tensordot(weight,means,1);c=np.tensordot(weight,noise,1)
    template=.8*signed_templates(m,kernel)[0]+.2*m
    cov=.35*c+.65*np.diag(c.diagonal())+.025*np.eye(len(c))
    return (q-fit[j].mean((0,1)))@solve(cov,template.T,assume_a='pos')

if __name__=='__main__':
    root=load_paths().demo
    x=event_stats(root/'train/mice1/session1.npz',134)
    assert np.isfinite(x).all() and np.all(x[...,2]<=x[...,0])
    for f in range(4):run_retrieval(f,event_model=(event_stats,score,OUT))
