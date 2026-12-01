"""Use posterior decisions for two glyph parts when an intact glyph is uncertain."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scripts.exp32_expected_ocf import posterior


def patch_similarity(pictures):
    ink=pictures.astype(np.float32)/255
    smooth=gaussian_filter(ink,(0,1.6,1.6))
    fields=[smooth]
    for deriv in [(0,2,0),(0,0,2),(0,1,1)]:
        edge=gaussian_filter(ink,(0,1.,1.),order=deriv)
        fields.extend([gaussian_filter(np.maximum(edge,0),(0,1,1)),
                       gaussian_filter(np.maximum(-edge,0),(0,1,1))])
    masks=[(slice(None),slice(0,32)),(slice(None),slice(32,None)),
           (slice(0,32),slice(None)),(slice(32,None),slice(None))]
    sims=[]
    for ay,ax in masks:
        features=[]
        for field in fields:
            x=field[:,ay,ax][:,1::3,1::3].reshape(len(ink),-1)
            # Equal overall influence of ink and signed contour features.
            x=x/max(float(np.sqrt(np.mean(x*x))),1e-6)
            features.append(x)
        a=np.concatenate(features,axis=1)
        norm=(a*a).sum(1)
        cross=a@a.T
        sims.append(cross/np.maximum(norm[:,None]+norm[None,:]-cross,1e-5))
    return sims


class RadicalAtlas:
    def __init__(self,pixels,ids,temperature=.20,min_gain=.03):
        self.temperature=temperature
        self.min_gain=min_gain
        self.ids=ids
        self.pixels=pixels
        self.parts=patch_similarity(pixels[ids])
        self.index={}
        self.images=[]

    def choose(self,score):
        p=posterior(score,self.temperature)
        n=len(p)
        # Truncate to 48 likely glyphs and preserve sharply peaked whole-image decisions.
        top=np.argpartition(p,-min(48,n),axis=1)[:,-min(48,n):]
        out=[]
        for row,candidates in enumerate(top):
            prob=p[row,candidates]
            prob=prob/prob.sum()
            if prob.max()>.6:
                out.append(self.ids[candidates[prob.argmax()]])
                continue
            ix=np.ix_(candidates,candidates)
            utility=np.array([s[ix]@prob for s in self.parts])
            # An intact output is favored, unless two separate donors clearly improve fit.
            whole=utility.mean(0).argmax()
            chosen=None
            best=self.min_gain
            for axis,(left,right) in enumerate([(0,1),(2,3)]):
                u,v=utility[left],utility[right]
                li,ri=u.argmax(),v.argmax()
                gain=float((u[li]-u[whole]+v[ri]-v[whole])/2)
                if li!=ri and gain>best:
                    best=gain
                    chosen=(axis,self.ids[candidates[li]],self.ids[candidates[ri]])
            if chosen is None:
                out.append(self.ids[candidates[whole]])
            else:
                if chosen not in self.index:
                    axis,i,j=chosen
                    a,b=(self.pixels[i].T,self.pixels[j].T) if axis==0 else (self.pixels[i],self.pixels[j])
                    # Select the least ink-disruptive seam near the middle of the patch.
                    seam=min(range(28,37),key=lambda k: np.count_nonzero(a[k-1]!=b[k])+0.15*np.count_nonzero(a[k-1]|b[k]))
                    image=np.concatenate([a[:seam],b[seam:]],axis=0)
                    image=image.T if axis==0 else image
                    self.index[chosen]=len(self.pixels)+len(self.images)
                    self.images.append(image)
                out.append(self.index[chosen])
        return np.asarray(out)

    def bank(self):
        return np.concatenate([self.pixels,np.stack(self.images)]) if self.images else self.pixels
