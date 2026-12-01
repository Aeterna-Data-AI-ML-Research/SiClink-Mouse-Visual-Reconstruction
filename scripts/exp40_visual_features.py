"""Image-only morphology descriptors used by the OCF decision model."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scripts.exp32_radicals import patch_similarity


def jaccard(a,b=None):
    a=a.reshape(len(a),-1).astype('f')
    b=a if b is None else b.reshape(len(b),-1).astype('f')
    cross=a@b.T
    total=np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]
    return cross/np.maximum(total-cross,1e-7)


def pair_features(images):
    x=images.astype('f')/255
    features=patch_similarity(images)
    ink=x.mean((1,2))
    features.extend([np.broadcast_to(ink[:,None],(len(x),len(x))),np.broadcast_to(ink[None,:],(len(x),len(x)))])
    for sigma in (1.,2.,4.):
        s=gaussian_filter(x,(0,sigma,sigma))
        features.append(jaccard(s[:,2::4,2::4]))
        xx,xy,yy=[gaussian_filter(x,(0,sigma,sigma),order=o) for o in [(0,0,2),(0,1,1),(0,2,0)]]
        orient=[]
        for angle in np.arange(4)*np.pi/4:
            c,t=np.cos(angle),np.sin(angle)
            field=c*c*xx+2*c*t*xy+t*t*yy
            for sign in (1,-1):
                pool=gaussian_filter(np.maximum(sign*field,0),(0,1.6,1.6))
                orient.append(pool[:,2::4,2::4])
        feat=np.stack(orient,axis=1)
        features.append(jaccard(feat))
        tiles=[jaccard(feat[:,:,i:i+8,j:j+8]) for i in (0,8) for j in (0,8)]
        features.extend([np.min(tiles,axis=0),np.max(tiles,axis=0),np.mean(tiles,axis=0)])
        if sigma==1.:
            best=features[-4].copy()
            for dy,dx in [(0,1),(1,0),(1,1),(1,-1)]:
                shifted=np.roll(feat,(dy,dx),axis=(2,3))
                if dy:
                    shifted[:,:,:dy]=0
                if dx>0:
                    shifted[:,:,:,:dx]=0
                elif dx<0:
                    shifted[:,:,:,dx:]=0
                shift=jaccard(feat,shifted)
                np.maximum(best,shift,out=best)
                np.maximum(best,shift.T,out=best)
            features.append(best)
    return features


