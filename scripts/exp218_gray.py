"""Budgeted expected-OCF experiment. Blind image search, independent inner targets."""
from scripts.exp216_calibration import *
from scripts import exp214_pixels as px
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
BANDS=4
PER=3
STEPS=20
DRAWS=8
VAL=64
def render(base,refs):
    x=torch.from_numpy(base.astype('f')/255).requires_grad_()
    for j in range(2):
        opt=torch.optim.Adam([x],lr=.25)
        for i in range(STEPS//2):
            r=torch.tensor((refs[:,j*(STEPS//2)+i].reshape(-1,64,64)>=128).astype("f"))
            opt.zero_grad(set_to_none=True)
            value=px.utility(x.repeat_interleave(DRAWS,dim=0),r)
            (-value.reshape(len(base),-1).mean(1).sum()).backward()
            opt.step()
            with torch.no_grad(): x.clamp_(0,1)
    assert torch.isfinite(x).all()
    return px.float_to_uint8_png_pixels(x.detach().numpy())
def bench():
    px.smoke()
    p=(np.load(e.paths.demo/'train/pictures.npz')['images']>=128).astype('B')*255
    r=p[np.random.default_rng(218).integers(len(p),size=(2,STEPS,DRAWS))]
    b=p[:2]
    t=time.monotonic()
    single=np.concatenate([render(b[i:i+1],r[i:i+1]) for i in range(2)])
    mid=time.monotonic()
    pair=render(b,r)
    end=time.monotonic()
    diff=int(np.abs(pair.astype(int)-single).max())
    print('benchmark',mid-t,end-mid,diff)
    d.write(O/'graybench.json',dict(single_seconds=mid-t,batched_seconds=end-mid,max_pixel_diff=diff))
    assert diff<=1
def rowpath(split,block,i):
    return C/f'gray_{split}_{stem(*block)}_{i}.npz'
def optimize(args):
    split,block,indices,base,refs,validation,features=args
    torch.set_num_threads(1)
    paths=[rowpath(split,block,i) for i in indices]
    if all(p.exists() for p in paths):return
    t=time.monotonic()
    image=render(base,refs)
    def score(x):
        return px.eval_ocf_uint8(np.repeat(x,VAL,axis=0),validation.reshape(-1,64,64)).reshape(len(x),VAL)
    gains=score(image)-score(base)
    elapsed=(time.monotonic()-t)/len(paths)
    for k,p in enumerate(paths):
        e.save(p,gray=image[k],base=base[k],seconds=elapsed,
               features=np.r_[features[k],gains[k].mean(),gains[k].std()/np.sqrt(VAL)])
def sample(split,block):
    f,m,j=block
    bank=e.load_fold_ids(f).seen
    binary=(np.load(e.paths.official/'train/pictures.npz')['images'][bank]>=128).astype("B")*255
    p=get(split,'ref',block)
    available=rows(f,m) if split=='inner' else np.arange(N)
    H=entropy(p)
    # No use of row IDs for ranking, stratify by entropy and sample at fixed cost.
    seed=21800+1000*f+100*int(m[-1])+10*j+int(split=='outer')
    rng=np.random.default_rng(seed)
    ix=np.concatenate([rng.choice(b,size=PER,replace=False) for b in np.array_split(available[np.argsort(H[available])],BANDS)])
    pred=(p[ix]@d.util_t3(f).T).argmax(1)
    best=np.sort(p[ix],axis=1)[:,-2:]
    feat=np.column_stack([H[ix],best[:,1],best[:,1]-best[:,0],(p[ix]**2).sum(1)])
    draws=np.stack([rng.choice(N,size=STEPS*DRAWS+VAL,p=z.astype('d')/z.sum(dtype='d')) for z in p[ix]])
    return ix,binary[pred],binary[draws[:,:-VAL]].reshape(len(ix),STEPS,DRAWS,64,64),binary[draws[:,-VAL:]],feat
def prepare():
    torch.set_num_threads(1)
    if not (O/'graybench.json').exists():bench()
    t=time.monotonic()
    with get_context('spawn').Pool(4) as pool:
        for split in ('inner','outer'):
            for block in blocks:
                dest=C/f'sample_{split}_{stem(*block)}.npy'
                if dest.exists(): continue
                while not path(split,'ref',block).exists(): time.sleep(10)
                ix,b,r,v,x=sample(split,block)
                jobs=[(split,block,*[a[i:i+2] for a in (ix,b,r,v,x)]) for i in range(0,len(ix),2)]
                pool.map(optimize,jobs,chunksize=1)
                save(dest,ix)
                print(split,block,'elapsed',round(time.monotonic()-t),flush=True)
def read_rows(split,block):
    ids=e.load_fold_ids(block[0]).seen
    bank=np.load(e.paths.official/'train/pictures.npz')['images'][ids]
    ix=np.load(C/f'sample_{split}_{stem(*block)}.npy')
    data=[dict(np.load(rowpath(split,block,i))) for i in ix]
    x=np.stack([z['features'] for z in data])
    gray=np.stack([z['gray'] for z in data])
    base=np.stack([z['base'] for z in data])
    scores=px.eval_ocf_uint8(gray,bank[ix])
    old=px.eval_ocf_uint8(base,bank[ix])
    return ix,x,scores,old,float(sum(z['seconds'] for z in data))
def evaluate_gray():
    # Fit one regularized benefit regressor per fold using inner data alone.
    rules={}
    for f in (0,1):
        sets=[read_rows('inner',b) for b in blocks if b[0]==f]
        x=np.concatenate([z[1] for z in sets])
        y=np.concatenate([z[2]-z[3] for z in sets])
        from sklearn.model_selection import GroupKFold,cross_val_predict
        groups=np.concatenate([e.load_fold_ids(f).seen[z[0]] for z in sets])
        model=make_pipeline(StandardScaler(),Ridge(alpha=60))
        pred=cross_val_predict(model,x,y,groups=groups,cv=GroupKFold(n_splits=3))
        cv=np.where((x[:,-2]>0)&(pred>0),y,0)
        model.fit(x,y)
        rules[f]=dict(center=model[0].mean_.tolist(),scale=model[0].scale_.tolist(),weight=model[1].coef_.tolist(),bias=float(model[1].intercept_),n=len(x),inner_oof=float(cv.mean()),inner_mc=float(np.where(x[:,-2]>0,y,0).mean()))
    d.write(O/'freeze218.json',rules)
    diag=[]
    for f in range(2):
        for m in mice:
            ref=reference(f,m)
            arms={k:ref['score'].copy() for k in ['grayMC','grayLearn']}
            pics={k:ref['pred'].astype(int) for k in arms}
            for j in range(3):
                blk=(f,m,j)
                ix,x,s,b,seconds=read_rows('outer',blk)
                rows0=j*N+ix
                np.testing.assert_allclose(ref['score'][rows0],b,atol=.0002)
                rule=rules[f]
                expected=x[:,-2]
                benefit=((x-rule['center'])/rule['scale'])@rule['weight']+rule['bias']
                keep=(expected>0)&(benefit>0)
                arms['grayMC'][rows0[expected>0]]=s[expected>0]
                arms['grayLearn'][rows0[keep]]=s[keep]
                pics['grayLearn'][rows0[keep]]=-1
                pics['grayMC'][rows0[expected>0]]=-1
                for i,row in enumerate(rows0):
                    diag.append(dict(f=f,m=m,row=int(row),band=int(i//PER),mc=float(expected[i]),learn=float(benefit[i]),keep=bool(keep[i]),delta=float(s[i]-b[i]),seconds=seconds/len(ix)))
            for name,values in arms.items():
                e.save(resultfile(name,f,m),**dict(ref,score=values,pred=pics[name]))
    d.write(O/'gray_details.json',diag)
    summarize(218,list(arms),'grayLearn')
if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    else:evaluate_gray()
