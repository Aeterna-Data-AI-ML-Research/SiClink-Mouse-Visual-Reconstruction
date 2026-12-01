"""Reliable temporal components of visual responses learned from labeled source repeats."""
import numpy as np
from scipy.linalg import eigh,solve
from scripts.exp32_gaussian import signed_templates
from scripts.exp32_latency import align

def time_bank(raw,profile):
    shape=raw.shape
    bins=raw.reshape(-1,*shape[-2:])
    regular,post=align(bins,profile)
    centers=np.arange(1,25,3)
    smooth=np.exp(-.5*((np.arange(25)[:,None]-centers)/1.65)**2).astype('f')
    smooth/=smooth.sum(0)
    result=np.zeros((len(bins),shape[-2],len(centers)),dtype='f')
    for i,delta in enumerate(range(-2,3)):
        mat=np.zeros_like(smooth)
        np.add.at(mat,np.clip(np.arange(25)+delta,0,24),smooth)
        result+=(bins@mat)*post[:,i,None,None]
    return regular.reshape(*shape[:2],-1),result.reshape(*shape[:3],-1)

def time_components(days,task):
    # Per-unit cross-repeat covariance in smooth temporal coordinates.
    centered=[x-x.mean((0,1)) for x in days]
    means=np.stack([x.mean(1) for x in centered])
    n,r,d,k=days[0].shape
    within=np.zeros((d,k,k),dtype='d')
    for x,m in zip(centered,means):
        e=(x-m[:,None]).transpose(2,0,1,3).reshape(d,-1,k)
        within+=e.transpose(0,2,1)@e/(len(days)*n*(r-1))
    mids=means.transpose(2,0,1,3).reshape(d,-1,k)
    total=mids.transpose(0,2,1)@mids/(len(days)*n)
    pooled=means.mean(0).transpose(1,0,2)
    aligned=(len(days)*(pooled.transpose(0,2,1)@pooled)/n-total)/(len(days)-1)
    signal=aligned if task=='t2' else .5*aligned+.5*(total-within/r)
    filt=[]
    for s,w in zip(signal,within):
        reg=.85*w+.15*np.diag(w.diagonal())+max(1e-6,.05*np.trace(w)/k)*np.eye(k)
        val,vec=eigh((s+s.T)/2,reg)
        filt.append(vec[:,-3:]*np.sqrt(np.clip(val[-3:],.006,2)))
    return np.array(filt,dtype='f')

def project(x,bank):
    return np.einsum('nruk,ukp->nrup',x,bank,optimize=True).reshape(*x.shape[:2],-1)

def score_time(days,filt,query,kernel,session):
    xs=[project(x,filt) for x in days]
    obs=project(query,filt)
    # Each axis is noise-normalized by the source generalized eigenproblem.
    # Keep its training reliability after per-day centering.
    means=[];cov=[]
    for x in xs:
        m=x.mean(1);means.append(m-m.mean(0))
        e=(x-m[:,None]).reshape(-1,m.shape[1])
        cov.append(e.T@e/(len(m)*(x.shape[1]-1)))
    weights=np.ones(len(xs))/len(xs)
    if session is not None:
        weights*=.5;weights[session]+=.5
    m=np.tensordot(weights,np.array(means),1)
    c=np.tensordot(weights,np.array(cov),1)
    mean=.75*signed_templates(m,kernel)[0]+.25*m
    x=obs.mean(1);x=x-(x.mean(0) if session is None else xs[session].mean((0,1)))
    c=.55*c+.45*np.diag(c.diagonal())+max(.025,.2*np.median(c.diagonal()))*np.eye(len(c))
    return x@solve(c,mean.T,assume_a='pos')

