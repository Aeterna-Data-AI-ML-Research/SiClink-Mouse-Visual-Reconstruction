"""Regularized common-covariance discriminant with glyph-conditioned transformed means."""
import numpy as np
from scipy.linalg import solve

from siclink.exp28_krr_assign.features import krr


def signed_templates(samples,kernel):
    mean=samples.mean(0)
    alpha=kernel['K_inv']@(samples-mean)
    return kernel['K_tt']@alpha+mean,kernel['K_ct']@alpha+mean


class GaussianEncoder:
    def __init__(self,fit,kernel):
        self.fit_repeats=fit[0].shape[1]
        self.train=[2*np.sqrt(s+.375) for s in fit]
        self.means=[s.mean(1) for s in self.train]
        self.gains=[m.mean(0) for m in self.means]
        self.scales=[np.maximum(m.std(0),.08) for m in self.means]
        self.standard=[(s-g)/d for s,g,d in zip(self.train,self.gains,self.scales)]
        self.pooled=np.mean([x.mean(1) for x in self.standard],0)
        self.kt,self.kc=signed_templates(self.pooled,kernel)
        self.kernel=kernel
        self.covs=[]
        for norm in self.standard:
            residual=(norm-norm.mean(1,keepdims=True)).reshape(-1,norm.shape[-1])
            cov=residual.T@residual/(len(norm)*(norm.shape[1]-1))
            self.covs.append(cov)

    def likelihood(self,trials,session,unseen,weight):
        if session is None:
            raw=2*np.sqrt(trials+.375)
            # Estimate held-session modulation on unlabeled groups; separate trial noise diagonals.
            center=raw.mean((0,1))
            data=raw.mean(1)
            observed_var=data.var(0)
            noise=raw.var(1,ddof=1).mean(0)
            # Match the variance convention of 3-repeat source means.
            scale=np.sqrt(np.maximum(observed_var+noise*(1/self.fit_repeats-1/raw.shape[1]),.08**2))
            query=(data-center)/scale
            template=.75*self.kt+.25*self.pooled
            cov=np.mean(self.covs,axis=0)
        else:
            raw=2*np.sqrt(trials+.375)
            query=(raw.mean(1)-self.gains[session])/self.scales[session]
            own=signed_templates(self.standard[session].mean(1),self.kernel)
            template=.5*(own[int(unseen)]+(self.kc if unseen else self.kt))
            cov=.5*(self.covs[session]+np.mean(self.covs,0))
        # Regularization controls low-variance noise amplification in feature space.
        cov=.6*cov+.4*np.diag(np.maximum(np.diag(cov),.1))+.03*np.eye(len(cov))
        transform=solve(cov,(template*np.sqrt(weight)).T,assume_a='pos')
        return (query*np.sqrt(weight))@transform


def add_evidence(base,other,weight=.5):
    # Preserve candidate score dispersion and each row's weight in global assignment.
    other=other-other.mean(1,keepdims=True)
    scaled=other*base.std(1,keepdims=True)/np.maximum(other.std(1,keepdims=True),1e-8)
    return scaled if weight is None else base+weight*scaled
