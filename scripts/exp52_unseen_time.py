"""Transfer repeat-reliable temporal features to the 340 unseen candidates."""
import json
import sys
import numpy as np
from scipy.linalg import solve
from scripts.exp32_expected_ocf import posterior
from scripts.exp32_gaussian import signed_templates,add_evidence
from scripts.exp32_promoted import read_recording,refine_unseen
from scripts.exp39_spatial_gaussian import make_kernel,rich_features,spatial_operators,SpatialEvidence
from scripts.exp40_portable import pair_utility_matrix
from scripts.exp50_temporal_filters import time_bank,time_components,project
from scripts.supervise_exp32 import RUNS,launch
from siclink.exp28_krr_assign.features import krr,reliability
from siclink.ocf_bank import ExactPairOCFMemo,eval_ocf_closed_bank
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits

OUT=RUNS/'exp52_unseen_time'
def open_time_evidence(days,queries,kernel):
    filters=time_components(days,'t3')
    xs=[project(x,filters) for x in days]
    centers=[x.mean((0,1)) for x in xs]
    means=[x.mean(1)-c for x,c in zip(xs,centers)]
    covs=[]
    for x in xs:
        e=(x-x.mean(1,keepdims=True)).reshape(-1,x.shape[-1])
        covs.append(e.T@e/(len(x)*(x.shape[1]-1)))
    pooled=signed_templates(np.mean(means,0),kernel)[1]
    aux=[]
    for i,raw in enumerate(queries):
        q=project(raw,filters).mean(1)-centers[i]
        temp=.5*(signed_templates(means[i],kernel)[1]+pooled)
        c=.5*(covs[i]+np.mean(covs,0))
        c=.55*c+.45*np.diag(c.diagonal())+max(.025,.2*np.median(c.diagonal()))*np.eye(len(c))
        aux.append(q@solve(c,temp.T,assume_a='pos'))
    return aux

def run(f,arms):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    folds=make_fold_splits(img,seed=0)
    ctrl=RUNS/'exp44_unseen_utility'
    if f<4:
        sp=folds[f];u=sp.unseen_targets;ids=sp.seen_targets;days=sp.train_sessions;nr=3
        forest=RUNS/'exp40_expected_utility'/f'forest_f{f}.npz'
    else:
        pool=np.setdiff1d(np.arange(len(img)),np.concatenate([s.unseen_targets for s in folds]))
        u=np.random.default_rng(3205).permutation(pool)[680+340*(f-4):680+340*(f-3)]
        ids=np.setdiff1d(np.arange(len(img)),u)
        days=[f'session{i}' for i in range(1,5)];nr=4
        forest=ctrl/f'forest_f{f}.npz'
    assert (len(u),len(ids))==(340,2408)
    with np.load(forest) as z: util=pair_utility_matrix(pix[u],dict(z))
    bank=pix.astype('f')/255
    kernel=make_kernel(rich_features(bank),ids,u)
    ops=spatial_operators(bank,ids,u,kernel)
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(ctrl/'exact_pairs.npz')
    memo.path=OUT/'pairs.npz'
    if memo.path.exists():memo.load()
    results={m:[] for m in arms}
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in entries if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0] for s in days]
        train=[a[ids,:nr] for a in raw]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        truth=np.stack([u[np.random.default_rng(3200+100*f+10*mi+i).permutation(340)] for i in range(len(days))])
        fit,temporal=zip(*[time_bank(x,p) for x,p in zip(train,profiles)])
        queries,y=zip(*[time_bank(x[t],p) for x,t,p in zip(raw,truth,profiles)])
        model=SpatialEvidence(fit,kernel,ops)
        means=[x.mean(1) for x in fit];gains=[x.mean(0) for x in means]
        pu=krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],0),kernel)[1]
        w=[reliability(m,x[:,0],kernel,power=.5) for m,x in zip(means,fit)]
        rates=[.5*(krr(m,kernel)[1]+pu*g) for m,g in zip(means,gains)]
        aux=[model.score(x,i,w[i],True) for i,x in enumerate(queries)]
        extra=open_time_evidence(temporal,y,kernel)
        with np.load(ctrl/f't0.22_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(truth.ravel(),z['truth']);control=z['pred'];base=z['scores']
        for m in [0.,*arms]:
            combined=aux if m==0 else [add_evidence(a,b,m) for a,b in zip(aux,extra)]
            _,ls=refine_unseen([x.sum(1) for x in queries],rates,w,combined,4,True)
            chosen=u[np.concatenate([np.argmax(posterior(x,.22)@util.T,axis=1) for x in ls])]
            if m==0:
                np.testing.assert_array_equal(chosen,control);continue
            vals=eval_ocf_closed_bank(chosen,truth.ravel(),pix,memo,n_workers=4)
            scores=np.take_along_axis(vals.reshape(truth.shape),np.argsort(truth,axis=1),axis=1).mean(0)
            results[m].append((scores,base))
            np.savez_compressed(OUT/f't1_{m:.2f}_f{f}_{mouse}.npz',scores=scores,truth=truth.ravel(),pred=chosen)
    for m,pair in results.items():
        a,b=np.mean(pair,axis=0)
        (OUT/f't1_{m:.2f}_f{f}.json').write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=52)),indent=2))
def main():
    OUT.mkdir(exist_ok=True)
    (OUT/'NOTES.md').write_text('Use the three reliable time filters per neuron to predict responses to new glyphs by centered kernel regression, then add their regularized population discriminant to the existing spatial likelihood. Test relative strengths .35 and .75 with all original .22 expected-OCF decisions retained. Qualify on +0.5 in both discovery folds, verify >0 in both reserve and both fresh glyph sets. Same seed, sources, 10-ms bins and 340 held glyphs as exp44.\n')
    arms=[.35,.75]
    for f in range(6):
        if not launch(['scripts/exp52_unseen_time.py',str(f),*map(str,arms)],OUT/f'f{f}.log'):return
        gains={m:json.loads((OUT/f't1_{m:.2f}_f{f}.json').read_text())['delta_mean'] for m in arms}
        if f==1:
            worst={m:min(gains[m],json.loads((OUT/f't1_{m:.2f}_f0.json').read_text())['delta_mean']) for m in arms}
            best=max(worst,key=worst.get)
            if worst[best]<.5:break
            arms=[best]
        if f>=2 and min(gains.values())<=0:break
    (OUT/'finished').touch()
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]),list(map(float,sys.argv[2:])))
    else:main()
