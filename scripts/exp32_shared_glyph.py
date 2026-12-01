"""Align unlabelled session blocks using cross-covariances fitted on known stimuli."""
import numpy as np
from scipy.linalg import eigh, svd
from scipy.special import softmax


def features(known, observed):
    x=2*np.sqrt(known+.375)
    q=2*np.sqrt(observed+.375)
    # Center the query separately to absorb a block-level gain difference.
    x-=x.mean(0)
    q-=q.mean(0)
    scale=np.maximum(np.sqrt(np.mean(x*x,axis=0)),.10)
    x=x/scale
    q=q/scale
    e,v=eigh(x.T@x/len(x))
    whitener=v/np.sqrt(.65*np.maximum(e,0)+.35)
    return x@whitener,q@whitener


def affinities(anchors,counts):
    reps=[features(a,c/4) for a,c in zip(anchors,counts)]
    messages={}
    for i,(a,x) in enumerate(reps):
        for j in range(i):
            b,y=reps[j]
            u,s,vt=svd(a.T@b/len(a),full_matrices=False)
            # Suppress directions no stronger than finite-size sample noise.
            threshold=np.sqrt((a.shape[1]+b.shape[1])/len(a))
            strength=np.maximum(s[:48]-threshold,0)
            xp=(x@u[:,:len(strength)])*np.sqrt(strength)
            yp=(y@vt[:len(strength)].T)*np.sqrt(strength)
            cross=xp@yp.T
            cross/=np.maximum(np.linalg.norm(xp,axis=1)[:,None]*np.linalg.norm(yp,axis=1),1e-8)
            # Balanced soft association avoids several anchors claiming a single target.
            p=softmax(3.0*cross/max(float(cross.std()),1e-6),axis=1)
            for _ in range(20):
                p/=np.maximum(p.sum(0),1e-20)
                p/=np.maximum(p.sum(1,keepdims=True),1e-20)
            messages[i,j]=p
            messages[j,i]=p.T/np.maximum(p.T.sum(1,keepdims=True),1e-20)
    return messages
