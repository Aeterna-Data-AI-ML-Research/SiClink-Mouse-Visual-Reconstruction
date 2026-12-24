"""Fold-local convex probability stacking with shrinkage and matched seed controls."""
from scripts.exp216_calibration import *
from scipy.optimize import minimize
def inputs(split,b):
    probs=[get(split,k,b) for k in ('ship','five','ten')]
    features=np.column_stack([entropy(p) for p in probs]+[np.log(p.max(1)) for p in probs]+
        [np.sqrt(probs[i]*probs[j]).sum(1) for i,j in [(0,1),(0,2),(1,2)]])
    return probs,features
def optimize(x,y,penalty):
    def loss(v):
        w=v.reshape(x.shape[1],3)
        q=softmax(x@w,axis=1)
        p=(q*y).sum(1,keepdims=True).clip(1e-30)
        grad=x.T@(q-q*y/p)/len(y)+penalty[:,None]*w
        return -np.log(p).mean()+.5*np.sum(penalty[:,None]*w*w),grad.ravel()
    res=minimize(loss,np.zeros(x.shape[1]*3),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'maxiter':500})
    assert res.success
    return res.x.reshape(x.shape[1],3)
def fit_fusion(f):
    xx=[]; yy=[]
    for m in mice:
        ix=rows(f,m)
        x=[];y=[]
        for j in range(3):
            probs,features=inputs('inner',(f,m,j))
            x.append(features[ix])
            y.append(np.stack([np.diag(p)[ix] for p in probs],1))
        xx.append(np.vstack(x));yy.append(np.vstack(y).astype('d'))
    y=np.vstack(yy)
    global_w=softmax(optimize(np.ones((len(y),1)),y,np.array([.001]))[0])
    result={'global':global_w.tolist()}
    for m,x,y in zip(mice,xx,yy):
        mean=x.mean(0)
        sd=x.std(0).clip(.025)
        z=np.column_stack([np.ones(len(x)),(x-mean)/sd])
        mouse=softmax(optimize(z[:,:1],y,np.array([.001]))[0])
        coeff=optimize(z,y,np.r_[.001,np.full(z.shape[1]-1,.025)])
        mix=softmax(z@coeff,axis=1)
        result[m]=dict(mean=mean.tolist(),sd=sd.tolist(),coef=coeff.tolist(),mouse=mouse.tolist(),
          mean_weights=mix.mean(0).tolist(),inner_nll=float(-np.log((y*mix).sum(1)).mean()),
          evidence_corr=np.corrcoef(np.log(y.clip(1e-30)).T).tolist())
    return result
def fusion(block,settings):
    f,m,j=block
    p,x=inputs('outer',block)
    a=settings[m]
    z=np.column_stack([np.ones(len(x)),(x-a['mean'])/a['sd']])
    weights=softmax(z@np.asarray(a['coef']),axis=1)
    def blend(w):
        w=np.broadcast_to(np.asarray(w,dtype='f'),(len(x),3))
        assert (w>=0).all()
        np.testing.assert_allclose(w.sum(1),1,atol=1e-6)
        return pos(sum(w[:,i:i+1]*v for i,v in enumerate(p)))
    # Matched exp70 weight, CNN count, calibration and fusion algorithm.
    same=d.sinkhorn(.5*(get('outer','fiveL',block)+get('outer','altL',block)),1)
    return dict(globalW=blend(settings['global']),mouseW=blend(a['mouse']),conditionalW=blend(weights),
                fiveOnly=pos(.5*(p[0]+p[1])),sameSeedPair=pos(.5*(p[0]+same)))
if __name__=='__main__':
    from scripts.exp216_data import prepare
    prepare(alt=True)
    evaluate(219,['globalW','mouseW','conditionalW','fiveOnly','sameSeedPair'],'conditionalW',fit_fusion,fusion)
    matched={}
    for f in (0,1):
        multi=cat([reference(f,m) for m in mice])
        single=cat([load('fiveOnly',f,m) for m in mice])
        same=cat([load('sameSeedPair',f,m) for m in mice])
        matched[str(f)]={k:compare(x,y) for k,x,y in [('two_five_vs_one',same,single),('five_ten_vs_one',multi,single),('five_ten_vs_two_five',multi,same)]}
    d.write(O/'extra219.json',matched)
