import time; t0=time.time()
import numpy as np
from PIL import Image, ImageDraw
rs=lambda a,w,h:np.asarray(Image.fromarray(a).resize((w,h),Image.BOX if w<a.shape[1] and h<a.shape[0] and a.shape[0]==256 else Image.BICUBIC))
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, map_coordinates
T='/tmp/siclink260/'; rng=np.random.default_rng(3); tr=np.load(T+'poolpg5.npz')['images'][:2748]; ti=(tr>127).mean((1,2)); chk=np.random.default_rng(9).permutation(2748)[:343]; use=np.setdiff1d(np.arange(2748),chk)
li,vl,an=use[ti[use]<.175],use[ti[use]<.15],use; print('light',len(li),'very light',len(vl))
def fit(a):
    k=a>100
    if k.sum()<60: return None
    r,c=np.flatnonzero(k.any(1)),np.flatnonzero(k.any(0)); a=a[r[0]:r[-1]+1,c[0]:c[-1]+1]; s=min(48/max(a.shape),1.15); h,w=max(int(round(a.shape[0]*s)),1),max(int(round(a.shape[1]*s)),1); b=rs(a,w,h) if (h,w)!=a.shape else a; o=np.zeros((64,64),'u1'); y,x=(64-h)//2,(64-w)//2; o[y:y+h,x:x+w]=b[:64,:64]; return o
def stroke(a):
    k=np.argwhere(a>127); (y0,x0),(y1,x1)=k.min(0),k.max(0); kind=rng.integers(4); y,x=rng.uniform(y0,y1),rng.uniform(x0,x1); n=rng.uniform(.35,.95)
    if kind==0: L=n*(x1-x0); p=(x-L/2,y),(x+L/2,y)
    elif kind==1: L=n*(y1-y0); p=(x,y-L/2),(x,y+L/2)
    elif kind==2: L=n*.5*(y1-y0); p=(x+L/3,y-L/2),(x-L/3,y+L/2)
    else: L=.22*(y1-y0); p=(x-L/3,y-L/2),(x+L/3,y+L/2)
    big=Image.new('L',(256,256)); q=[(int(round(np.clip(u,x0,x1)*4)),int(round(np.clip(v,y0,y1)*4))) for u,v in p]; ImageDraw.Draw(big).line([q[0],q[1]],fill=255,width=17); return np.maximum(a,rs(np.asarray(big),64,64))
sd=lambda a:edt(a>127)-edt(a<=127)
def morph(a,b,t): return (np.clip((1-t)*sd(a)+t*sd(b)+1.,0,1)*255).astype('u1')
def warp(a,amp,s=9): d=[gaussian_filter(rng.normal(size=(64,64)),s) for _ in range(2)]; d=[amp*q/q.std() for q in d]; y,x=np.mgrid[:64,:64]; return map_coordinates(a.astype('f4'),[y+d[0],x+d[1]],order=1).clip(0,255).astype('u1')
F=[lambda:tr[rng.choice(li)],lambda:tr[rng.choice(vl)],lambda:stroke(tr[rng.choice(li)]),lambda:stroke(stroke(tr[rng.choice(li)])),lambda:stroke(stroke(tr[rng.choice(vl)])),lambda:morph(tr[rng.choice(li)],tr[rng.choice(li)],.5),lambda:morph(tr[rng.choice(li)],tr[rng.choice(li)],.33),lambda:warp(tr[rng.choice(li)],2.5),lambda:warp(tr[rng.choice(li)],4.),lambda:morph(tr[rng.choice(an)],tr[rng.choice(an)],.5)]
X,C=[],[]
for c,f in enumerate(F):
    n=0
    while n<420:
        o=fit(f())
        if o is not None: X.append(o); C.append(c); n+=1
X,C=np.array(X),np.array(C); np.savez(T+'poolgh.npz',images=np.concatenate([tr,X]),code=np.r_[np.full(2748,-1),C]); print('ink',[(X[C==k]>127).mean().round(3) for k in range(10)],f'{time.time()-t0:.0f}s')
g=np.zeros((10*66,16*66),'u1')+60
for c in range(10):
    for i,a in enumerate(X[C==c][:16]): g[c*66:c*66+64,i*66:i*66+64]=a
Image.fromarray(g).save('/tmp/siclink262/gmod/sheeth.png')
