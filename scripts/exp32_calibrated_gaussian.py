"""Fit the residual calibration and covariance of transformed spike templates."""
import numpy as np
from scipy.linalg import solve
from scripts.exp32_gaussian import GaussianEncoder, signed_templates


class Calibration:
    def __init__(self,pairs,noise_adjustment):
        pred=np.concatenate([p for p,_ in pairs])
        y=np.concatenate([q for _,q in pairs])
        self.pm=pred.mean(0)
        self.ym=y.mean(0)
        p=pred-self.pm
        y=y-self.ym
        self.scale=np.maximum(p.std(0),.10)
        design=p/self.scale
        # Learn a regularized residual rotation/scaling around identity.
        self.coef=solve(design.T@design+len(y)*.9*np.eye(y.shape[1]),design.T@(y-p),assume_a='pos')
        error=y-p-design@self.coef
        cov=error.T@error/len(error)+noise_adjustment
        d=np.maximum(np.diag(cov),.1)
        # Shrink covariance and impose a variance floor after the repeat-count adjustment.
        self.cov=.55*cov+.45*np.diag(d)+.08*np.eye(len(d))
        val,axes=np.linalg.eigh(self.cov)
        self.whitener=axes/np.sqrt(np.maximum(val,.08))

    def score(self,query,template,w):
        p=template-self.pm
        p=(p+p/self.scale@self.coef)*np.sqrt(w)
        q=(query-self.ym)*np.sqrt(w)
        return (q@self.whitener)@(p@self.whitener).T


class CalibratedGaussian(GaussianEncoder):
    def __init__(self,fit,kernel):
        super().__init__(fit,kernel)
        self.models={}
        inv=kernel['K_inv']
        row=inv.sum(1)
        # Analytic leave-one-out with the fold-specific arithmetic-mean intercept
        # used by signed_templates. Kernel and regularizer stay fixed.
        n=len(inv)
        weights=inv/np.diag(inv)[:,None]
        self.loo=np.eye(n)-weights+(row/np.diag(inv))[:,None]*(1-np.eye(n))/(n-1)

    def likelihood(self,trials,session,unseen,weight):
        key=(session,unseen)
        means=[x.mean(1) for x in self.standard]
        if session is None:
            pairs=[]
            for i,observed in enumerate(means):
                pool=np.mean(means[:i]+means[i+1:],axis=0)
                pred=.75*signed_templates(pool,self.kernel)[0]+.25*pool
                pairs.append((pred,observed))
            model=Calibration(pairs,-np.mean(self.covs,axis=0)/12)
            template=.75*self.kt+.25*self.pooled
            z=2*np.sqrt(trials+.375)
            var=z.mean(1).var(0)+z.var(1,ddof=1).mean(0)*(1/3-1/trials.shape[1])
            query=(z.mean(1)-z.mean((0,1)))/np.sqrt(np.maximum(var,.08**2))
        else:
            own=signed_templates(means[session],self.kernel)
            template=.5*(own[int(unseen)]+(self.kc if unseen else self.kt))
            query=((2*np.sqrt(trials+.375)).mean(1)-self.gains[session])/self.scales[session]
            if key not in self.models:
                if unseen:
                    pred=self.loo@(.5*(means[session]+self.pooled))
                    model=Calibration([(pred,means[session])],-self.covs[session]/12)
                else:
                    pairs=[]
                    for rep in range(3):
                        remaining=[np.delete(x,rep,axis=1).mean(1) for x in self.standard]
                        pooled=np.mean(remaining,axis=0)
                        p=signed_templates(.5*(remaining[session]+pooled),self.kernel)[0]
                        pairs.append((p,self.standard[session][:,rep]))
                    model=Calibration(pairs,0.)
                self.models[key]=model
            model=self.models[key]
        return model.score(query,template,weight)
