"""Leave-day-out split-repeat neural denoising for session adaptation."""
import sys,json
import numpy as np
from scipy.linalg import solve
from scripts.exp50_reliable_time import (RUNS,load_paths,make_fold_splits,prepare_stimuli,read_recording,
    time_bank,time_components,view,score_time,posterior,add_evidence,ExactPairOCFMemo,eval_ocf_closed_bank,
    paired_sample_bootstrap_z)
OUT=RUNS/'exp73_evidence_ladder'


def transfer(source,target):
    # Fit on one repeat pair and apply to a disjoint pair; swap and average.
    result=[]
    for a,b,c,d in [(0,1,2,3),(2,3,0,1)]:
        x,y=target[:,a],target[:,b]
        mu=(x.mean(0)+y.mean(0))*.5
        x,y=x-mu,y-mu
        cov=(x.T@x+y.T@y)/(2*len(x))
        cross=(x.T@y+y.T@x)/(2*len(x))
        reg=.25*cov.diagonal().mean()*np.eye(len(cov))
        # Prior from source-day repeat pairs stabilizes the target-day map.
        mapper=solve(cov+reg,cross+reg@source,assume_a='pos')
        result.append(((target[:,[c,d]]-mu)@mapper+mu).astype('f'))
    return np.maximum(np.concatenate(result,axis=1),0)


def prior(fit):
    maps=[]
    for x in fit:
        x=x-x.mean((0,1))
        u,v=x[:,0],x[:,1]
        cov=(u.T@u+v.T@v)/(2*len(x))
        cross=(u.T@v+v.T@u)/(2*len(x))
        maps.append(solve(cov+.15*np.eye(len(cov)),cross,assume_a='pos'))
    return np.mean(maps,0)


def run(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids))==(340,2408)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    ctrl=RUNS/'exp50_reliable_time'
    memo=ExactPairOCFMemo(ctrl/'pairs.npz');memo.path=OUT/f't2_pairs{f}.npz'
    allrows=[]
    for mouse in ('mice1','mice2'):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        train=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit,days=zip(*(time_bank(x,p) for x,p in zip(train,profiles)))
        q,y=time_bank(raw[-1],np.mean(profiles,0))
        temp=score_time(days,time_components(days,'t2'),y,kernel,None)
        l=view(fit,q,kernel,None)[2]
        corrected=transfer(prior(fit),q)
        revised=view(fit,.75*q+.25*corrected[:,[2,3,0,1]],kernel,None)[2]
        decode=lambda s:ids[(posterior(add_evidence(s,temp,.75),.2)@u.T).argmax(1)]
        with np.load(ctrl/f't2_0.75_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(decode(l),z['pred'])
            truth,base=z['truth'],z['scores']
        pred=decode(revised)
        score=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=5)
        allrows.append((score,base))
    a,b=np.mean(allrows,axis=0)
    r=dict(candidate=float(a.mean()),control=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=73))
    (OUT/f't2_f{f}.json').write_text(json.dumps(r,indent=2))
    print(f,r,flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    z=load_block(load_paths().demo/'train/mice1/session1.npz',134)['X']
    x=np.resize(z,(100,4,12)).astype('f')
    assert np.isfinite(transfer(prior([x]),x)).all()
    for f in map(int,sys.argv[1:]):run(f)
