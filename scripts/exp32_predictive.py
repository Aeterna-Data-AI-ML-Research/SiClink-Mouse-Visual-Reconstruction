"""Discriminant learned from errors of out-of-fold rate predictions, per task."""
import numpy as np
from scipy.linalg import eigh

from siclink.exp28_krr_assign.features import krr


def shape(x,w):
    return x/np.maximum(x@w,.1)[:,None]


def cov(x):
    v=x-x.mean(0)
    return v.T@v/max(1,len(v)-1)


class PredictiveScore:
    def __init__(self,pairs,w,n):
        # Each pair contains one actual training block and out-of-fit rate predictions.
        errors=[]
        adjustments=[]
        for x,rate in pairs:
            actual=shape(x.mean(1),w)
            errors.append(actual-shape(rate,w))
            if x.shape[1]>1:
                repeated=shape(x.reshape(-1,x.shape[-1]),w).reshape(x.shape)
                res=(repeated-repeated.mean(1,keepdims=True)).reshape(-1,x.shape[-1])
                within=res.T@res/(len(x)*(x.shape[1]-1))
                adjustments.append((1/n-1/x.shape[1])*within)
        covariance=np.mean([cov(e) for e in errors],axis=0)
        if adjustments:
            covariance+=np.mean(adjustments,axis=0)
        diag=np.maximum(np.diag(covariance),1e-10)
        scale=np.sqrt(diag)
        corr=covariance/(scale[:,None]*scale[None,:])
        val,axes=eigh(corr)
        # Shrink toward diagonal noise and cap precision of low-variance directions.
        precision=1/np.maximum(.65*val+.35,.25)
        self.project=axes*np.sqrt(precision)/scale[:,None]
        self.w=w

    def score(self,obs,template):
        o=(shape(obs,self.w)*np.sqrt(self.w))@self.project
        p=(shape(template,self.w)*np.sqrt(self.w))@self.project
        return o@p.T-.5*np.sum(p*p,axis=1)[None,:]


def unseen_models(fit,kernel,weights):
    means=[x.mean(1) for x in fit]
    gains=[np.maximum(m.mean(0),.001) for m in means]
    pool=np.mean([m/g for m,g in zip(means,gains)],axis=0)
    inv=kernel['K_inv']
    h=inv.sum(1)
    residual=inv-np.outer(h,h)/h.sum()
    hloo=np.eye(len(inv))-residual/np.maximum(np.diag(residual),1e-10)[:,None]
    pc=hloo@pool
    models=[]
    for x,m,g,w in zip(fit,means,gains,weights):
        pred=.5*(np.maximum(hloo@m,.01)+np.maximum(pc,.01)*g)
        models.append(PredictiveScore([(x,pred)],w,4))
    return models


def day_model(fit,kernel,w):
    means=[x.mean(1) for x in fit]
    pairs=[]
    for i,x in enumerate(fit):
        mean=np.mean(means[:i]+means[i+1:],axis=0)
        rate=.75*krr(mean,kernel)[0]+.25*mean
        rate*=np.clip((x.mean((0,1))+.001)/(rate.mean(0)+.001),.25,4)
        pairs.append((x,rate))
    return PredictiveScore(pairs,w,4)


def single_models(fit,kernel,weights):
    pairs=[[] for _ in fit]
    for hold in range(3):
        means=[np.delete(x,hold,axis=1).mean(1) for x in fit]
        gains=[np.maximum(m.mean(0),.001) for m in means]
        pool=krr(np.mean([m/g for m,g in zip(means,gains)],axis=0),kernel)[0]
        for i,(x,m,g) in enumerate(zip(fit,means,gains)):
            rate=.5*(krr(m,kernel)[0]+pool*g)
            pairs[i].append((x[:,hold:hold+1],rate))
    return [PredictiveScore(p,w,1) for p,w in zip(pairs,weights)]


def combine(base,extra,mode):
    extra=extra-extra.mean(1,keepdims=True)
    ratio=base.std(1,keepdims=True)/np.maximum(extra.std(1,keepdims=True),1e-8)
    if mode=='predictive':
        return extra*ratio
    return base+.65*extra*ratio
