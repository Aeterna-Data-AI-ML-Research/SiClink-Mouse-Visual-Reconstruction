"""Measure independent split-half agreement on the true 20-repeat Task 1 blocks."""
import argparse
import base64
import json
from pathlib import Path
import re
import zlib

import numpy as np
from scripts.run_exp32_overnight import decode_joint,rich_features,make_kernel,session_cubes,load_train
from scripts.exp32_gaussian import GaussianEncoder
from scripts.exp32_latency import align
from scripts.exp32_glyph_banks import edge_maps
from scripts.exp32_local_readout import fit_local_rates
from scripts.supervise_exp32 import HOME_RUN
from siclink.paths import load_paths
from siclink.validation import make_fold_splits
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp28_krr_assign.features import krr,reliability


def candidates(path):
    text=path.read_text()
    encoded=re.search(r'^CAND_BITS = "([A-Za-z0-9+/=]+)"',text,re.M)[1]
    buf=zlib.decompress(base64.b64decode(encoded))
    return np.unpackbits(np.frombuffer(buf,'B')).reshape(340,64,64).astype('f')


def temporal(root,mouse,sessions,ids):
    catalog=json.loads((root/'catalog.json').read_text())['blocks']
    training=[]
    test=[]
    base=[]
    wins=[(i,i+1) for i in range(25)]
    for name in sessions:
        src=next(e for e in catalog if e['split']=='train' and (e['mouse'],e['session'])==(mouse,name))
        dst=next(e for e in catalog if e.get('task')=='task1' and (e['mouse'],e['session'])==(mouse,name))
        raw=load_block(root/src['path'],src['n_units'],windows=wins)
        order=np.lexsort((raw['ids'].astype(str),raw['y'])).reshape(-1,4)
        bins=raw['X'].reshape(-1,src['n_units'],25)
        template=bins[order[ids].ravel()].mean(0)
        aligned,_=align(bins[order[ids].ravel()],template)
        training.append(aligned.reshape(len(ids),4,-1))
        raw=load_block(root/dst['path'],dst['n_units'],windows=wins)
        assert np.all(np.diff(raw['gp'])==20) and len(raw['ids'])==340
        bins=raw['X'].reshape(-1,dst['n_units'],25)
        aligned,_=align(bins,template)
        test.append(aligned.reshape(340,20,-1))
        b=load_block(root/dst['path'],dst['n_units'])
        base.append(b['X'].reshape(340,20,-1))
    return training,test,base


def estimates(fit,kernel,local):
    means=[x.mean(1) for x in fit]
    gains=[m.mean(0) for m in means]
    _,pool=krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],0),kernel)
    weights=[]; rates=[]
    for i,(x,m,g) in enumerate(zip(fit,means,gains)):
        r=.5*(krr(m,kernel)[1]+pool*g)
        if local is not None:
            r=.5*(r+local[i])
        rates.append(r)
        weights.append(reliability(m,x[:,0],kernel,power=.5))
    return rates,weights,means


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--notebook-text',type=Path,required=True)
    args=parser.parse_args()
    paths=load_paths()
    official=paths.official
    pics=np.load(official/'train/pictures.npz')['images']
    bank=np.concatenate([(pics>=128).astype('f'),candidates(args.notebook_text)])
    split=make_fold_splits(pics,seed=0)[0]
    ids=split.seen_targets
    assert len(ids)==2408
    unseen=np.arange(len(pics),len(bank))
    kernel=make_kernel(rich_features(bank),ids,unseen)
    edges=edge_maps(bank)
    from scripts.exp39_spatial_evidence import spatial_operators,SpatialEvidence
    ops=spatial_operators(bank,ids,unseen,kernel)
    blocks=load_train(official)
    sessions=[*split.train_sessions,split.heldout_session]
    policy=json.loads((HOME_RUN/'frozen_plan.json').read_text())
    result={}
    for mi,mouse in enumerate(('mice1','mice2')):
        baseline_fit=[x[ids] for x in session_cubes(blocks,mouse,split,len(pics))]
        aligned_fit,aligned_test,base_test=temporal(official,mouse,sessions,ids)
        primary=policy[f't1/{mouse}']['arm']
        assert primary in ('local__gaussian','gaussian_only','gaussian_strong','latency_gauss','gaussian','base')
        result[mouse]={}
        for arm in dict.fromkeys(['base',primary,'latency_combo','spatial_latency']):
            aligned=arm in ('latency_combo','latency_gauss','spatial_latency')
            fit,test=(aligned_fit,aligned_test) if aligned else (baseline_fit,base_test)
            local=None
            if arm=='local__gaussian':
                fitmean=np.concatenate([x.mean(1) for x in fit],axis=1)
                reduced=fit_local_rates(edges,ids,unseen,fitmean)[len(ids):]
                local=np.split(reduced,len(fit),axis=1)
            r,w,m=estimates(fit,kernel,local)
            gaussian=GaussianEncoder(fit,kernel) if arm!='base' else None
            if arm=='spatial_latency':
                gaussian=SpatialEvidence(fit,kernel,ops)
            mode={'spatial_latency':'gaussian_strong','local__gaussian':'gaussian','latency_combo':'gaussian_strong','latency_gauss':'gaussian'}.get(arm,arm)
            decisions=[]
            # Even and odd repeats partition each original 20-trial group without overlap.
            for positions in [np.arange(0,20,2),np.arange(1,20,2),np.arange(20)]:
                ts=[b[:,positions] for b in test]
                counts=[b.sum(1) for b in ts]
                aux=[gaussian.likelihood(b,i,True,w[i]) for i,b in enumerate(ts)] if gaussian else None
                if arm=='spatial_latency':
                    aux=[gaussian.score(b,i,w[i],True) for i,b in enumerate(ts)]
                pred=decode_joint(counts,r,w,m,mode,aux,n_repeat=len(positions),sessions_per_mouse=len(fit))
                decisions.append(np.stack(pred))
            a,b,full=decisions
            result[mouse][arm]=dict(n=int(a.size),half_agreement=float(np.mean(a==b)),
                                   session_agreement=(a==b).mean(1).tolist(),
                                   agreement_with_full=float(np.mean([(a==full).mean(),(b==full).mean()])))
        print(mouse,result[mouse],flush=True)
    (HOME_RUN/'task1_split_half.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
