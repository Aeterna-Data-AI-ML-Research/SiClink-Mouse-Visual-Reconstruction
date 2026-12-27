"""How far does knowing the sort of shapes carry? Simulated shapes (rare Unicode and light font characters, response of the model + model error + noise of 20 trials), likeliest candidate (temperature 1, no drawing step) against the truth, official OCF (shift only, ocfdiff.fast),
when every candidate whose ink overlaps the truth by more than cut is taken out: cut .5 = no relative at all ... 1 = the truth itself is in the list. Also the share of the shapes whose top picture is the truth. Mixed line: share s of the shapes has its true picture in the list.
usage: ceiling4.py mouse [n=120]"""
import sys, time
H='/Volumes/pics/kaggle/SiClink/wt-o3q3w6/scripts/'; sys.path[:0]=[H+'exp262_new',H+'exp260_task4']
import numpy as np
from diag import load
import ocfdiff
m=sys.argv[1]; n=int(sys.argv[2]) if len(sys.argv)>2 else 120; t0=time.time(); d=load(m); P,ink,lab,fam=np.asarray(d['P']),d['ink'],d['lab'],d['fam']; N=len(P); bits=np.asarray(d['bits'][:N]); rng=np.random.default_rng(3)
im=lambda i: np.unpackbits(bits[i],axis=1).reshape(-1,64,64); c=np.flatnonzero((ink[:N]>.12)&(ink[:N]<.20)&np.isin(lab[:N],[1,fam.index('rare')])); t=rng.choice(c,n,replace=False)
y=P[t]+rng.normal(size=(n,P.shape[1])).astype('f4'); E=y@P.T-.5*(P**2).sum(1); B=im(t).reshape(n,-1).astype('f4'); sz=ink[:N]*4096; X=np.concatenate([B@np.unpackbits(bits[a:a+16384],axis=1).astype('f4').T for a in range(0,N,16384)],1); I=X/(B.sum(1)[:,None]+sz-X)
o=[]
for cut in (.5,.6,.7,.8,.95,1.01):
    e=np.where(I>cut,-1e9,E); b=e.argmax(1); nr=np.where(I>cut,0,I).max(1).mean(); s=ocfdiff.fast(im(b).astype('f4'),im(t).astype('u1')); o.append(s); print(f'{m} overlap up to {cut:4.2f}: likeliest picture scores {s.mean():5.1f} +- {s.std()/n**.5:.1f} (nearest candidate overlaps {nr:.2f}; its picture is the truth in {100*(b==t).mean():.0f}%) [{time.time()-t0:.0f}s]',flush=True)
