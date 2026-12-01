"""Use early post-onset activity as a covariate for stimulus-evoked excitability."""
import json

import numpy as np
from scipy.linalg import solve

from siclink.exp28_krr_assign.baseline import load_block


def early_sessions(root):
    blocks={}
    for e in json.loads((root/'catalog.json').read_text())['blocks']:
        if e['split']=='train':
            blocks[e['mouse'],e['session']]=load_block(root/e['path'],e['n_units'],windows=[(0,3)])
    return blocks


class EarlyState:
    def __init__(self,early,late):
        # Remove glyph means before learning weights so putative stimulus tuning is not used as noise.
        x=2*np.sqrt(early+.375)
        center=x-x.mean(1,keepdims=True)
        self.scale=np.maximum(center.std((0,1)),.08)
        xx=(center/self.scale).reshape(-1,early.shape[-1])
        rates=np.maximum(late.mean((0,1)),.1)
        yy=((late-late.mean(1,keepdims=True))/rates).reshape(-1,late.shape[-1])
        self.beta=solve(xx.T@xx+len(xx)*.4*np.eye(xx.shape[1]),xx.T@yy,assume_a='pos')

    def gains(self,early):
        x=2*np.sqrt(early+.375)
        x=(x-x.mean((0,1)))/self.scale
        z=np.clip(x@self.beta,-.8,.8)
        g=np.exp(z)
        return g/g.mean((0,1))


def conditional_score(trials,rate,w,gains):
    # The weighted log-gain times count term is a row constant in glyph assignment.
    mu=np.maximum(rate,.01)
    weighted=trials*w
    score=weighted.sum(1)@np.log(mu).T
    for x,g in zip(weighted.transpose(1,0,2),gains.transpose(1,0,2)):
        score-=x.sum(1,keepdims=True)*np.log(np.maximum((g*w)@mu.T,1e-10))
    return score


def signal_variance(x):
    # Unbiased between-glyph modulation from distinct trial pairs.
    a=x-x.mean(0,keepdims=True)
    v=((a.sum(1)**2).sum(0)-(a*a).sum((0,1)))/((len(x)-1)*x.shape[1]*(x.shape[1]-1))
    return np.maximum(v,1e-6)


def calibrate_day(fit,observed,rate,kernel):
    from siclink.exp28_krr_assign.features import krr
    means=[x.mean(1) for x in fit]
    corrs=[]
    for i,m in enumerate(means):
        source=np.mean(means[:i]+means[i+1:],axis=0)
        pred=.75*krr(source,kernel)[0]+.25*source
        pred*=np.clip((m.mean(0)+.001)/(pred.mean(0)+.001),.25,4)
        p=pred-pred.mean(0)
        cov=np.mean(p*(m-m.mean(0)),axis=0)
        corrs.append(cov/np.sqrt(np.maximum(pred.var(0)*signal_variance(fit[i]),1e-7)))
    rho=np.clip(np.median(corrs,axis=0),0,1)
    var=signal_variance(observed)
    raw=np.clip(rho*np.sqrt(var/np.maximum(rate.var(0),1e-5)),.25,2.5)
    # Shrink unstable individual window slopes toward their six-window unit average.
    unit=raw.reshape(-1,6).mean(1,keepdims=True)
    slope=.5+.25*(raw+np.broadcast_to(unit,(len(unit),6)).ravel())
    center=rate.mean(0)
    return np.maximum(center+(rate-center)*slope,.01)
