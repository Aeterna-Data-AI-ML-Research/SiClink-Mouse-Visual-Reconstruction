"""Fit a finite mixture of population gain patterns using repeated training stimuli."""
import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp

from siclink.exp28_krr_assign.features import krr,reliability


class GainStates:
    def __init__(self,fit,kernel):
        counts=[]
        predictions=[]
        for hold in range(3):
            means=[np.delete(x,hold,axis=1).mean(1) for x in fit]
            gain=[np.maximum(m.mean(0),.001) for m in means]
            pool=krr(np.mean([m/g for m,g in zip(means,gain)],0),kernel)[0]
            for x,m,g in zip(fit,means,gain):
                predictions.append(.5*(krr(m,kernel)[0]+pool*g))
                counts.append(x[:,hold])
        w=np.mean([reliability(x.mean(1),x[:,0],kernel,power=.5) for x in fit],0).astype('f')
        x=np.asarray(np.concatenate(counts)*w,dtype='f')
        r=np.asarray(np.maximum(np.concatenate(predictions),.01)*w,dtype='f')
        n=x.sum(1)
        r/=np.maximum(r.sum(1,keepdims=True),1e-8)
        residual=x-n[:,None]*r
        scale=np.maximum(residual.std(0),.1)
        z=residual/scale
        _,axes=eigh(z.T@z/len(z),subset_by_index=[len(w)-2,len(w)-1])
        initial=axes.T*np.sqrt(len(w))*.22
        b=np.concatenate([initial,-initial]).clip(-1,1)
        prior=np.full(4,.25,dtype='f')
        for iteration in range(32):
            expb=np.exp(b)
            norm=np.maximum(r@expb.T,1e-8)
            logits=x@b.T-n[:,None]*np.log(norm)+np.log(prior)
            post=np.exp(logits-logsumexp(logits,axis=1,keepdims=True))
            observed=post.T@x
            expected=((post*n[:,None]/norm).T@r)*expb
            # Weak identity-centered pseudocounts discourage states supported by a few spikes.
            next_b=b+.7*np.log((observed+80)/(expected+80))
            next_b=.90*next_b+.1*np.repeat(next_b.reshape(4,-1,6).mean(2),6,axis=1)
            next_b-=next_b.mean(1,keepdims=True)
            b=next_b.clip(-1.25,1.25)
            prior=(post.sum(0)+len(post)*.015)/(len(post)*1.06)
        assert np.isfinite(b).all() and abs(prior.sum()-1)<1e-3
        self.b=b
        self.prior=prior

    def correction(self,trials,rate,w):
        ratew=np.maximum(rate,.01)*w
        scale=np.maximum(ratew.sum(1),1e-8)
        norm=np.log(np.maximum(ratew@np.exp(self.b).T,1e-8)/scale[:,None])
        result=np.zeros((len(trials),len(rate)),dtype='d')
        for x in trials.transpose(1,0,2):
            weighted=x*w
            n=weighted.sum(1)
            sufficient=weighted@self.b.T+np.log(self.prior)
            correction=np.full_like(result,-np.inf)
            for k in range(len(self.prior)):
                np.logaddexp(correction,sufficient[:,k,None]-n[:,None]*norm[None,:,k],out=correction)
            result+=correction
        return result
