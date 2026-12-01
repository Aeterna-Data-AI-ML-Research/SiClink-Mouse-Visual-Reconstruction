"""Cross-day transfer from source sessions that best match target signal covariance."""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh
from scripts.exp32_session_transport import cross_repeat_covariance
from scripts.exp32_gaussian import signed_templates
from scipy.linalg import solve


def source_weights(transformed,observed):
    # A held-day repeat grouping is observed at inference. No one-to-one glyph
    # correspondences between source and target are used to weight the sessions.
    temp=[*transformed,observed]
    summary=[]
    for a in temp:
        center=a.mean((0,1))
        scale=np.maximum(a.std((0,1)),.12)
        summary.append(cross_repeat_covariance(((a-center)/scale).astype('d')))
    _,v=eigh(np.mean(summary,axis=0),subset_by_index=(len(summary[0])-32,len(summary[0])-1))
    small=np.array([(v.T@c@v).ravel() for c in summary])
    source,target=small[:-1],small[-1]
    n=len(source)
    size=max(float(np.sum(target**2)),1e-5)
    def objective(w):
        residual=w@source-target
        return (residual@residual)/size+.04*np.sum((w-1/n)**2)
    fit=minimize(objective,np.full(n,1/n),method='SLSQP',bounds=[(0,1)]*n,
                 constraints=[dict(type='eq',fun=lambda w:w.sum()-1)],options={'ftol':1e-9})
    if not fit.success:
        raise RuntimeError(fit.message)
    return .25/n+.75*fit.x


def evidence(fit,observed,kernel,w):
    transformed=[2*np.sqrt(x+.375) for x in fit]
    target=2*np.sqrt(observed+.375)
    weights=source_weights(transformed,target)
    standard=[]
    cov=[]
    for x in transformed:
        m=x.mean(1)
        std=np.maximum(m.std(0),.08)
        z=(x-m.mean(0))/std
        standard.append(z.mean(1))
        res=(z-z.mean(1,keepdims=True)).reshape(-1,x.shape[-1])
        cov.append(res.T@res/(len(x)*(x.shape[1]-1)))
    template=np.tensordot(weights,np.array(standard),axes=1)
    template=.75*signed_templates(template,kernel)[0]+.25*template
    covariance=np.tensordot(weights,np.array(cov),axes=1)
    covariance=.6*covariance+.4*np.diag(np.maximum(np.diag(covariance),.1))+.03*np.eye(len(w))
    var=target.mean(1).var(0)+target.var(1,ddof=1).mean(0)*(1/fit[0].shape[1]-1/target.shape[1])
    query=(target.mean(1)-target.mean((0,1)))/np.sqrt(np.maximum(var,.08**2))
    return (query*np.sqrt(w))@solve(covariance,(template*np.sqrt(w)).T,assume_a='pos')
