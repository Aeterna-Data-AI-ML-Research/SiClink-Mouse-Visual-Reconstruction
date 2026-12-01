"""Unlabeled session adaptation using split-repeat estimates of stimulus covariance."""
import numpy as np
from scipy.linalg import eigh


def cross_repeat_covariance(repeats):
    """All ordered distinct-repeat outer products estimate between-glyph covariance."""
    n,reps,d=repeats.shape
    assert reps>=2
    centered=repeats-repeats.mean(0,keepdims=True)
    pooled=centered.sum(1)
    flat=centered.reshape(-1,d)
    return (pooled.T@pooled - flat.T@flat)/((n-1)*reps*(reps-1))


def transport_rates(rate,fit,observed,rank=24,shrink=.5):
    # Compare stimulus shape in unit/window fractional modulation coordinates.
    def relative(a):
        return a/np.maximum(a.mean((0,1)),.04)-1
    src=np.mean([cross_repeat_covariance(relative(x).astype('d')) for x in fit],axis=0)
    dst=cross_repeat_covariance(relative(observed).astype('d'))
    # Common subspace so a held day's noise-only directions cannot rotate the full code.
    _,v=eigh((src+dst)*.5,subset_by_index=(len(src)-rank,len(src)-1))
    a=(v.T@src@v)
    b=(v.T@dst@v)
    ridge=max(.1,float(np.trace(a+b)/(2*rank))*.2)
    def power(matrix,exponent):
        val,vec=eigh(.5*(matrix+matrix.T))
        return (vec*np.maximum(val,ridge)**exponent)@vec.T
    a=a+ridge*np.eye(rank)
    b=b+ridge*np.eye(rank)
    root=power(a,.5)
    inv=power(a,-.5)
    trans=inv@power(root@b@root,.5)@inv
    # Limit distortion if an eigenmode is absent on either day.
    val,vec=eigh(trans)
    trans=(vec*(np.clip(val,.5,2.)-1))@vec.T
    center=rate.mean(0)
    scale=np.maximum(center,.04)
    normalized=(rate-center)/scale
    return np.maximum(rate+shrink*((normalized@v)@trans@v.T)*scale,.01)
