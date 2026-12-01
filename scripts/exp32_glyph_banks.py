"""Candidate encoding kernels from signed edges and spatially local comparisons."""
import numpy as np
from scipy.ndimage import gaussian_filter

from siclink.exp28_krr_assign.features import sqdist


def edge_maps(images):
    # 8x8 spatial grid; preserve contrast polarity as well as quadrature energy.
    outputs=[]
    for batch in np.array_split(images,max(1,(len(images)+95)//96)):
        channels=[]
        for sigma in (1.25,2.5,5.):
            def derivative(dy,dx):
                return (sigma**(dy+dx))*gaussian_filter(batch,(0,sigma,sigma),order=(0,dy,dx))
            xx,xy,yy=derivative(0,2),derivative(1,1),derivative(2,0)
            gx,gy=derivative(0,1),derivative(1,0)
            for angle in np.arange(4)*np.pi/4:
                c,s=np.cos(angle),np.sin(angle)
                even=c*c*xx+2*s*c*xy+s*s*yy
                odd=c*gx+s*gy
                for field in (np.maximum(even,0),np.maximum(-even,0),np.sqrt(even*even+odd*odd)):
                    smooth=gaussian_filter(field,(0,2,2))[:,4::8,4::8]
                    channels.append(np.sqrt(np.maximum(smooth,0)+1e-5))
        outputs.append(np.stack(channels,axis=1))
    return np.concatenate(outputs,axis=0)


def local_kernel(maps,seen,unknown,spatial):
    # Sum of patch RBFs approximates a population with local receptive fields.
    if spatial:
        patches=[maps[:,:,i:i+4,j:j+4] for i in (0,2,4) for j in (0,2,4)]
    else:
        patches=[maps]
    kt=0.
    kc=0.
    for patch in patches:
        f=patch.reshape(len(patch),-1)
        f=(f-f[seen].mean(0))/(f[seen].std(0)+1e-6)
        d=sqdist(f[seen],f[seen])
        gamma=1/(2*np.median(d))
        kt=kt+np.exp(-gamma*d)
        kc=kc+np.exp(-gamma*sqdist(f[unknown],f[seen]))
    return kt/len(patches),kc/len(patches)
