"""Reconstruct historical posterior banks with disjoint inner/outer query repeats."""
from scripts import exp208_encoder as e,exp209_decode as d
from pathlib import Path
import numpy as np
import json,sys,time,hashlib
NO_SUBMIT=True
assert NO_SUBMIT and e.ALLOW_KAGGLE_SUBMIT is False
root=e.paths.root
C=root/'.cache_tmp/exp216_220'
O=root/'runs/exp216_220'
C.mkdir(exist_ok=True)
O.mkdir(exist_ok=True)
N=e.N
mice=e.mice
blocks=[(f,m,j) for f in range(2) for m in mice for j in range(3)]
def stem(f,m,j): return f'f{f}_{m}_s{j}'
def sha(p):
    with p.open('rb') as file: return hashlib.file_digest(file,'sha256').hexdigest()
def hold(f,m):
    return np.load(e.cache/f'fit_f{f}_{m}_5.npz')['hold']
def rows(f,m):
    return np.setdiff1d(np.arange(N),hold(f,m))
def save(p,x):
    tmp=p.with_suffix('.partial.npy')
    np.save(tmp,x)
    tmp.replace(p)
def path(split,k,block): return C/f'{split}_{k}_{stem(*block)}.npy'
def get(split,k,block):
    return np.load(path(split,k,block),mmap_mode='r')
def pos(p):
    p=np.maximum(p,np.float32(1e-30))
    p/=p.sum(1,keepdims=True)
    assert np.isfinite(p).all() and p.min()>0
    return p
def compute(f,m,tag):
    b=10 if tag=='ten' else 5
    x,final,h,proxy,mean=d.inputs(f,m,b)
    if tag=='alt':
        z=np.load(C/f'second_{f}_{m}.npz')
        proxy,mean=z['proxy'],z['pred']
        np.testing.assert_array_equal(h,z['hold'])
    np.testing.assert_array_equal(h,hold(f,m))
    # Calibrate slopes and EB only on the same 340 proxy glyphs. No r4.
    B,a,beta,err,T,k,nll=d.calibrate(x[:,:,:3],proxy,h)
    w=d.eb_weights(x[:,:,:3],proxy,h,B,a,beta)
    for split,z,tmpl,r in [('inner',x,proxy,2),('outer',final,mean,3)]:
        s=e.covariance(z[:,:,:r])
        var=(B*(s@B)).sum(0).clip(.02)+k*err
        emp=z[:,:,:r].mean(2)@B
        mu=(tmpl@B*beta+a)*w[:,0]+emp*w[:,1]+d.other(emp)*w[:,2]
        q=z[:,:,r]@B
        for j in range(3):
            block=(f,m,j)
            l=d.likelihood(q[j],mu[j],var)/T
            save(path(split,tag+'L',block),l)
            save(path(split,tag,block),pos(d.sinkhorn(l,1)))
    print('ready',f,m,tag,T,k,nll,flush=True)
def prepare(alt=False):
    demo=np.load(e.paths.demo/'train/pictures.npz')['images']
    x=demo.astype('f').reshape(len(demo),-1)/255
    np.testing.assert_allclose(pos(d.sinkhorn(x@x.T)).sum(1),1,atol=1e-5)
    for f in (0,1):
        u=d.util_t3(f)
        ids=e.load_fold_ids(f).seen
        assert len(ids)==N==2408
        for m in mice:
            for key in (['alt'] if alt else ['five','ten']):
                if not path('outer',key,(f,m,2)).exists(): compute(f,m,key)
            if alt: continue
            original=np.load(root/f'runs/exp166_t3_hungarian/cache/revised_f{f}_{m}.npz')['revised']
            check=np.load(e.cache/f'e215multiblend_f{f}_{m}.npz')
            np.testing.assert_array_equal(check['truth'],np.tile(ids,3))
            for j in range(3):
                block=(f,m,j)
                for split in ['inner','outer']:
                    a=np.load(root/f'.cache_tmp/t3_joint_reranker/f{f}_{m}/r2_s{j}.npz')['ship'] if split=='inner' else original[j]
                    assert a.shape==(N,N)
                    np.testing.assert_allclose(a.sum(1),1.,atol=1e-5)
                    save(path(split,'ship',block),a)
                    l=.5*(get(split,'fiveL',block)+get(split,'tenL',block))
                    multi=d.sinkhorn(l,1)
                    mix=.5*(multi+a)
                    if split=='outer':
                        picks=ids[(mix@u.T).argmax(1)]
                        np.testing.assert_array_equal(picks,check['pred'][j*N:(j+1)*N])
                    save(path(split,'ref',block),mix)
                print('verified',stem(*block),flush=True)
if __name__=='__main__': prepare('--alt' in sys.argv)
