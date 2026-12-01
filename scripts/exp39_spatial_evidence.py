"""Spatially weighted encoding of transformed population responses."""
import numpy as np
from scipy.linalg import solve
from scripts.exp32_glyph_banks import edge_maps
from scripts.exp32_template_stack import Mixing
from scripts.exp32_gaussian import GaussianEncoder,signed_templates
from scripts.exp32_day_mixture import source_weights
from siclink.exp28_krr_assign.features import sqdist

def operator(tt,ct):
    inv=solve(tt+np.eye(len(tt)),np.eye(len(tt)),assume_a='pos')
    h=inv.sum(1)
    r=inv-np.outer(h,h)/h.sum()
    center=h/h.sum()
    return r.astype('f'),(ct@r+center).astype('f')


def spatial_operators(bank,ids,u,kernel):
    maps=edge_maps(bank)
    ops=[operator(kernel['K_tt'],kernel['K_ct'])]
    for iy in (0,2,4):
        for ix in (0,2,4):
            x=maps[:,:,iy:iy+4,ix:ix+4].reshape(len(bank),-1)
            x=(x-x[ids].mean(0))/(x[ids].std(0)+1e-6)
            dist=sqdist(x[ids],x[ids])
            gamma=1/max(2*np.median(dist),1e-6)
            ops.append(operator(np.exp(-gamma*dist),np.exp(-gamma*sqdist(x[u],x[ids]))))
    return ops


def stacked(ops,y):
    # Each neuron's six response windows share mixing weights. The held-glyph
    # predictions used to estimate them exclude the response of that glyph.
    known,unknown,loo=[],[],[]
    for resid,hc in ops:
        diff=resid@y
        known.append(y-diff)
        unknown.append(hc@y)
        loo.append(y-diff/np.maximum(resid.diagonal(),1e-8)[:,None])
    model=Mixing([1]+[0]*(len(ops)-1))
    model.add(loo,y)
    w=model.weights()
    return sum(a*w[:,i] for i,a in enumerate(known)),sum(a*w[:,i] for i,a in enumerate(unknown))


class SpatialEvidence(GaussianEncoder):
    def __init__(self,fit,kernel,ops):
        super().__init__(fit,kernel)
        local=[stacked(ops,x.mean(1)) for x in self.train]
        self.known=[(a-g)/s for (a,_),g,s in zip(local,self.gains,self.scales)]
        self.unknown=[(b-g)/s for (_,b),g,s in zip(local,self.gains,self.scales)]

    def score(self,trials,si,w,open_glyphs=False):
        z=2*np.sqrt(trials+.375)
        if si is None:
            weights=source_weights(self.train,z)
            pooled=np.tensordot(weights,np.array([x.mean(1) for x in self.standard]),axes=1)
            core=signed_templates(pooled,self.kernel)[0]
            local=np.tensordot(weights,np.array(self.known),axes=1)
            template=.75*(.5*core+.5*local)+.25*pooled
            cov=np.tensordot(weights,np.array(self.covs),axes=1)
            variance=z.mean(1).var(0)+z.var(1,ddof=1).mean(0)*(1/self.fit_repeats-1/trials.shape[1])
            query=(z.mean(1)-z.mean((0,1)))/np.sqrt(np.maximum(variance,.08**2))
        else:
            own=signed_templates(self.standard[si].mean(1),self.kernel)[int(open_glyphs)]
            core=.5*(own+(self.kc if open_glyphs else self.kt))
            components=self.unknown if open_glyphs else self.known
            local=.5*(components[si]+np.mean(components,axis=0))
            template=.5*core+.5*local
            query=(z.mean(1)-self.gains[si])/self.scales[si]
            cov=.5*(self.covs[si]+np.mean(self.covs,axis=0))
        cov=.6*cov+.4*np.diag(np.maximum(np.diag(cov),.1))+.03*np.eye(len(w))
        return (query*np.sqrt(w))@solve(cov,(template*np.sqrt(w)).T,assume_a='pos')


