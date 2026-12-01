"""Per-output local receptive fields estimated by leave-one-glyph-out KRR."""
import numpy as np
from scipy.linalg import solve
from scipy.special import softmax

from siclink.exp28_krr_assign.features import sqdist


def fit_local_rates(edge,ids,unknown,targets):
    # targets are glyph x output; output columns contain both mice, all sessions and time bins.
    n=len(ids)
    y=targets.astype('d')
    mu=y.mean(0)
    centered=y-mu
    sd=np.maximum(y.std(0),.03)
    rates,qualities=[],[]
    slices=[(slice(None),slice(None))]
    slices+= [(slice(i,i+4),slice(j,j+4)) for i in (0,2,4) for j in (0,2,4)]
    for ry,rx in slices:
        patch=edge[:,:,ry,rx].reshape(len(edge),-1)
        x=(patch-patch[ids].mean(0))/(patch[ids].std(0)+1e-6)
        d=sqdist(x[ids],x[ids])
        gamma=1/(2*np.median(d))
        kt=np.exp(-gamma*d).astype('d')
        kc=np.exp(-gamma*sqdist(x[unknown],x[ids])).astype('d')
        inv=solve(kt+np.eye(n),np.eye(n),assume_a='pos')
        alpha=inv@centered
        # Exact LOO residual with unpenalized intercept (generalized residual maker).
        h=inv.sum(1)
        denom=h.sum()
        beta=alpha-h[:,None]*(alpha.sum(0)/denom)
        intercept=mu+(h@centered)/denom
        loo=y-beta/np.maximum(np.diag(inv)-h*h/denom,1e-8)[:,None]
        improvement=1-np.mean(((loo-y)/sd)**2,axis=0)
        qualities.append(improvement)
        rates.append(np.concatenate((y-beta,kc@beta+intercept)).astype('f'))
    # Tie spatial gates across time bins for a neuron, retaining session-specific gates.
    benefit=np.asarray(qualities).reshape(len(slices),-1,6).mean(2)
    mix=np.repeat(softmax(benefit/.025,axis=0),6,axis=1)
    return np.maximum(sum(r*w for r,w in zip(rates,mix)),.01)
