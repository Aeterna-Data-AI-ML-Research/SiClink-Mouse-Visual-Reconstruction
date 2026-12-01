"""Per-neuron convex shrinkage of empirical and glyph-kernel response templates."""
import numpy as np
from scipy.linalg import solve


class Smoothers:
    def __init__(self,kernel):
        tt,ct=kernel['K_tt'],kernel['K_ct']
        self.ops=[]
        eye=np.eye(len(tt))
        for lam in (.1,1.,10.):
            inv=solve(tt+lam*eye,eye,assume_a='pos')
            intercept=inv.sum(1)/inv.sum()
            resid=inv-np.outer(inv.sum(1),intercept)
            known=eye-lam*resid
            unknown=ct@resid+intercept
            # For unseen-glyph tuning, each row is predicted without its glyph's response.
            loo=eye-resid/np.maximum(np.diag(resid),1e-10)[:,None]
            self.ops.append(tuple(v.astype('f') for v in (known,unknown,loo)))

    def features(self,own,pool,gain,kind):
        mats=[]
        if kind!='unseen' and kind!='loo':
            mats.extend([own,pool*gain])
        index={'known':0,'unseen':1,'loo':2}[kind]
        for ops in self.ops:
            h=ops[index]
            mats.extend([np.maximum(h@own,.01),np.maximum((h@pool)*gain,.01)])
        return mats


def project_simplex(x):
    ordered=np.sort(x,axis=1)[:,::-1]
    t=(np.cumsum(ordered,axis=1)-1)/np.arange(1,x.shape[1]+1)
    ix=np.sum(ordered>t,axis=1)-1
    return np.maximum(x-t[np.arange(len(x)),ix,None],0)


class Mixing:
    def __init__(self,prior):
        self.prior=np.asarray(prior)
        self.gram=0.
        self.rhs=0.

    def add(self,features,target):
        scale=np.sqrt(np.maximum(target.mean(0),.05))
        # Center on the first component. Weights sum to one so its coefficient cancels.
        offset=features[0]
        x=np.stack([(f-offset)/scale for f in features],axis=-1)
        x=x.reshape(len(x),-1,6,len(features)).transpose(1,0,2,3)
        x=x.reshape(x.shape[0],-1,x.shape[-1])
        y=((target-offset)/scale).reshape(len(target),-1,6).transpose(1,0,2)
        y=y.reshape(y.shape[0],-1,1)
        xt=x.transpose(0,2,1)
        self.gram=self.gram+(xt@x)/x.shape[1]
        self.rhs=self.rhs+(xt@y)[:,:,0]/x.shape[1]

    def weights(self):
        g=self.gram.astype('d')
        b=self.rhs.astype('d')
        penalty=.04*np.maximum(g.diagonal(axis1=1,axis2=2).mean(1),1e-5)
        g+=penalty[:,None,None]*np.eye(len(self.prior))
        b+=penalty[:,None]*self.prior
        w=np.broadcast_to(self.prior,b.shape).copy()
        step=1/np.maximum(np.linalg.eigvalsh(g)[:,-1],1e-8)
        y=w
        for iteration in range(100):
            next_w=project_simplex(y-step[:,None]*(np.einsum('uij,uj->ui',g,y)-b))
            y=next_w+(iteration/(iteration+3))*(next_w-w)
            w=next_w
        return np.repeat(w,6,axis=0)

    def predict(self,features):
        weights=self.weights()
        return np.maximum(sum(f*weights[:,i] for i,f in enumerate(features)),.01)


def pooled(means):
    gains=[np.maximum(m.mean(0),.001) for m in means]
    return np.mean([m/g for m,g in zip(means,gains)],axis=0),gains


def open_rates(fit,smoother):
    means=[x.mean(1) for x in fit]
    pool,gains=pooled(means)
    mix=Mixing([0,0,.5,.5,0,0])
    for m,g in zip(means,gains):
        mix.add(smoother.features(m,pool,g,'loo'),m)
    return [mix.predict(smoother.features(m,pool,g,'unseen')) for m,g in zip(means,gains)]


def single_rates(fit,smoother):
    mix=Mixing([0,0,0,0,.5,.5,0,0])
    for hold in range(3):
        means=[np.delete(x,hold,axis=1).mean(1) for x in fit]
        pool,gains=pooled(means)
        for m,g,x in zip(means,gains,fit):
            mix.add(smoother.features(m,pool,g,'known'),x[:,hold])
    means=[x.mean(1) for x in fit]
    pool,gains=pooled(means)
    return [mix.predict(smoother.features(m,pool,g,'known')) for m,g in zip(means,gains)]


def crossday_rates(fit,smoother,observed):
    mix=Mixing([.25,0,0,0,.75,0,0,0])
    means=[x.mean(1) for x in fit]
    def features(source,target_mean):
        simple=np.mean(source,axis=0)
        pool,_=pooled(source)
        mats=smoother.features(simple,pool,simple.mean(0),'known')
        return [r*np.clip((target_mean+.001)/(r.mean(0)+.001),.25,4) for r in mats]
    for i,m in enumerate(means):
        mix.add(features(means[:i]+means[i+1:],m.mean(0)),m)
    return mix.predict(features(means,observed.sum(1).mean(0)/observed.shape[1]))
