"""Estimate trial response latency from a training-only population time profile."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
from siclink.exp28_krr_assign.baseline import load_block,WINDOWS


def align(bins,profile):
    n,units,length=bins.shape
    shifts=np.arange(-2,3)
    centers=np.arange(3,21)
    smooth=np.maximum(gaussian_filter1d(profile,.75,axis=1),.002)
    flat=bins[:,:,centers].reshape(n,-1)
    weights=[]
    for shift in shifts:
        expected=smooth[:,centers-shift]
        conditional=expected/expected.sum(1,keepdims=True)
        weights.append(flat@np.log(conditional).ravel())
    post=softmax(np.stack(weights,1)/2-.5*(shifts/.9)**2,axis=1)
    out=np.zeros((n,units,len(WINDOWS)),dtype='f')
    for i,s in enumerate(shifts):
        for j,(a,b) in enumerate(WINDOWS):
            columns=np.clip(np.arange(a,b)+s,0,length-1)
            out[:,:,j]+=bins[:,:,columns].sum(2)*post[:,i,None]
    return out.reshape(n,-1),post


def blocks(root,split,fit_sessions=3,fit_repeats=3,repeat_order=None):
    catalog=json.loads((root/'catalog.json').read_text())['blocks']
    entries=[e for e in catalog if e['split']=='train']
    raw_windows=[(i,i+1) for i in range(25)]
    names=[*split.train_sessions,split.heldout_session]
    result={}
    for mouse in ('mice1','mice2'):
        source={}
        group=[e for e in entries if e['mouse']==mouse]
        def read(e):
            d=load_block(root/e['path'],e['n_units'],windows=raw_windows)
            return d,d['X'].reshape(len(d['X']),e['n_units'],25)
        for e in group:
            if e['session'] not in names[:fit_sessions]:
                continue
            d,bins=read(e)
            order=np.lexsort((d['ids'].astype(str),d['y'])).reshape(-1,4)
            if repeat_order is not None:
                order=order[:,repeat_order]
            chosen=order[split.seen_targets,:fit_repeats].ravel()
            source[e['session']]=bins[chosen].mean(0)
            del d,bins
        pooled=np.mean(list(source.values()),axis=0)
        for e in group:
            d,bins=read(e)
            profile=source.get(e['session'],pooled)
            d['X'],_=align(bins,profile)
            result[mouse,e['session']]=d
            del bins
    return result
