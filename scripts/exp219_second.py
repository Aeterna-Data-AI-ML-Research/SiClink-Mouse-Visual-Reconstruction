"""Matched five-bin seed with identical proxy split and training schedule."""
import numpy as np
import torch
from scripts import exp208_encoder as e
NO_SUBMIT=True
assert NO_SUBMIT and not e.ALLOW_KAGGLE_SUBMIT
dest=e.paths.root/'.cache_tmp/exp216_220'
def extra(f,m):
    name=f'second_{f}_{m}'
    path=dest/(name+'.npz')
    if path.exists(): return
    base=e.SEED+f*10+int(m[-1])
    seed=base+30000
    hold=np.load(e.cache/f'fit_f{f}_{m}_5.npz')['hold']
    np.testing.assert_array_equal(hold,np.random.default_rng(base).permutation(e.N)[:340])
    fit=np.setdiff1d(np.arange(e.N),hold)
    images,raw=e.get_data(f,m,5)
    torch.manual_seed(seed)
    model=e.Encoder(raw.shape[-1]//5,5).to(e.device)
    n=sum(p.numel() for p in model.parameters())
    assert n>=300000
    x=e.tensor(images[:,None].astype("f")/255)
    inner=e.standardize(raw[:,fit,:2],raw)
    a=e.fit(model,x,inner[:,:,:2],fit,90,.003,seed,dest/(name+'_proxy.pt'))
    proxy=e.predict(model,x)
    final=e.standardize(raw[:,:,:3],raw)
    b=e.fit(model,x,final[:,:,:3],np.arange(e.N),30,.0005,seed+100,dest/(name+'_full.pt'))
    pred=e.predict(model,x)
    assert a[-1]<a[0] and np.isfinite(pred).all()
    e.save(path,hold=hold,proxy=proxy,pred=pred,proxy_losses=a,losses=b,params=n)
    print(name,n,a[0],a[-1],b[-1])
if __name__=='__main__':
    e.smoke()
    for fold in (0,1):
        for mouse in e.mice: extra(fold,mouse)
