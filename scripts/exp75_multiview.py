"""Jointly identify repeated unseen glyphs across independently shuffled neural recordings."""
import json
import numpy as np
from scipy.linalg import eigh,svd
from scripts.exp73_t1 import (RUNS,load_paths,make_fold_splits,pair_utility_matrix,make_kernel,rich_features,
    spatial_operators,read_recording,time_bank,SpatialEvidence,krr,reliability,refine_unseen,posterior,
    ExactPairOCFMemo,eval_ocf_closed_bank,paired_sample_bootstrap_z)
from scripts.exp66_visual_retrieval import neural_features
OUT=RUNS/'exp75_multiview_matching'


def whiten(train,query):
    means=train.mean(1)
    mu=means.mean(0)
    sd=np.maximum(train.std((0,1)),.12)
    z=(means-mu)/sd
    cov=z.T@z/len(z)
    val,vec=eigh(cov)
    op=(vec/np.sqrt(np.maximum(val,0)+.30))@vec.T
    return z@op,((query.mean(1)-mu)/sd)@op


def pair_scores(left,right):
    x,a=left
    y,b=right
    u,s,v=svd(x.T@y/len(x),full_matrices=False)
    s=np.clip(s[:48],0,.93)
    # Joint Gaussian log density ratio: candidate-independent row and column
    # terms cancel under one-to-one matching.
    return ((a@u[:,:len(s)])*(s/(1-s*s)))@(b@v[:len(s)].T).T


def zrow(x):
    return (x-x.mean(1,keepdims=True))/np.maximum(x.std(1,keepdims=True),1e-6)


def joint(logits,views):
    count=len(views)
    affinities={}
    links={}
    for i in range(count):
        for j in range(i+1,count):
            s=pair_scores(views[i],views[j])
            affinities[i,j]=s
            affinities[j,i]=s.T
            links[i,j]=posterior(s,.25)
            links[j,i]=posterior(s.T,.25)
    unary=[zrow(l) for l in logits]
    def neighbors(i):return [j for j in range(count) if j!=i]
    transported=[np.mean([links[i,j]@unary[j] for j in neighbors(i)],0) for i in range(count)]
    direct=[posterior(a+.6*zrow(b),.22) for a,b in zip(unary,transported)]
    # Given assignments from other blocks, candidate c receives an expected
    # neural matching score against the observations softly assigned to c.
    p=[posterior(l,.22) for l in logits]
    for step in range(4):
        updated=[]
        for i in range(count):
            messages=[zrow(affinities[i,j]@p[j]) for j in neighbors(i)]
            updated.append(posterior(unary[i]+.75*np.mean(messages,0),.22))
        p=[.5*a+.5*b for a,b in zip(updated,p)]
    return direct,p,links


def run(f,stable=False,supervised=False):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images']
    pix=((img>=128)*255).astype('B')
    bank=pix.astype('f')/255

    sp=make_fold_splits(img,seed=0)[f]
    ids,u=sp.seen_targets,sp.unseen_targets
    assert (len(u),len(ids))==(340,2408)
    with np.load(RUNS/'exp40_expected_utility'/f'forest_f{f}.npz') as z: util=pair_utility_matrix(pix[u],dict(z))
    kernel=make_kernel(rich_features(bank),ids,u)
    ops=spatial_operators(bank,ids,u,kernel)
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    ctrl=RUNS/'exp44_unseen_utility'
    memo=ExactPairOCFMemo(ctrl/'exact_pairs.npz')
    memo.path=OUT/f't1_pairs{f}.npz'
    logits=[]; views=[]; truths=[]; splits=[]
    match_sources=[];match_queries=[]
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in entries if e['split']=='train' and (e['mouse'],e['session'])==(mouse,s)))[0] for s in sp.train_sessions]
        train=[x[ids,:3] for x in raw]
        truth=np.stack([u[np.random.default_rng(3200+100*f+10*mi+i).permutation(340)] for i in range(3)])
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
        fit=[time_bank(x,p)[0] for x,p in zip(train,profiles)]
        queries=[time_bank(x[t],p)[0] for x,t,p in zip(raw,truth,profiles)]
        model=SpatialEvidence(fit,kernel,ops)
        means=[x.mean(1) for x in fit]; gains=[m.mean(0) for m in means]
        pu=krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],0),kernel)[1]
        w=[reliability(m,x[:,0],kernel,power=.5) for m,x in zip(means,fit)]
        rates=[.5*(krr(m,kernel)[1]+pu*g) for m,g in zip(means,gains)]
        aux=[model.score(x,i,w[i],True) for i,x in enumerate(queries)]
        _,ls=refine_unseen([x.sum(1) for x in queries],rates,w,aux,4,True)
        with np.load(ctrl/f't0.22_f{f}_{mouse}.npz') as z:
            control=u[np.concatenate([(posterior(l,.22)@util.T).argmax(1) for l in ls])]
            np.testing.assert_array_equal(control,z['pred'])
            np.testing.assert_array_equal(truth.ravel(),z['truth'])
        if stable:
            for x,query in zip(train,[r[t] for r,t in zip(raw,truth)]):
                source=neural_features(x)
                splits.append([whiten(source,neural_features(query[:,h::2])) for h in (0,1)])
        if supervised:
            match_sources.extend(neural_features(x) for x in train)
            match_queries.extend(neural_features(x) for x in [r[t] for r,t in zip(raw,truth)])
        views.extend(whiten(neural_features(x),neural_features(r[t])) for x,r,t in zip(train,raw,truth))
        logits.extend(ls)
        truths.extend(truth)
    if supervised:
        from scripts.exp76_match import evaluate
        return evaluate(logits,match_sources,match_queries,pix[ids],truths,pix,u,util,memo,f)
    if stable:
        from scripts.exp75_stable_links import evaluate
        return evaluate(logits,splits,truths,pix,u,u,util,memo,f)
    direct,sync,links=joint(logits,views)
    # Truth is used here only for evaluation and the explicitly nondeployable oracle.
    truth=np.stack(truths)
    k=len(truth)
    hits=[np.mean(truth[j][link.argmax(1)]==truth[i]) for (i,j),link in links.items()]
    aligned=np.mean([zrow(l)[np.argsort(t)] for l,t in zip(logits,truth)],axis=0)
    oracle=[posterior(aligned[np.argsort(np.argsort(t))],.22) for t in truth]
    arms=dict(control=[posterior(l,.22) for l in logits],neural_links=direct,joint=sync,oracle_alignment=oracle)
    result=dict(pair_matching_accuracy=float(np.mean(hits)))
    samples={}
    for name,probs in arms.items():
        pred=u[np.stack([(p@util.T).argmax(1) for p in probs])]
        score=eval_ocf_closed_bank(pred,truth,pix,memo,n_workers=5).reshape(k,340)
        grouped=np.take_along_axis(score,np.argsort(truth,axis=1),axis=1).mean(0)
        samples[name]=grouped
        result[name]=dict(ocf=float(grouped.mean()),accuracy=float((pred==truth).mean()),
                          **paired_sample_bootstrap_z(grouped,samples['control'],seed=75+f))
    np.savez_compressed(OUT/f'scores_f{f}.npz',**samples)
    (OUT/f'f{f}.json').write_text(json.dumps(result,indent=2))
    print(f,{k:round(v['delta_mean'],3) for k,v in result.items() if isinstance(v,dict)},flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    demo=load_block(load_paths().demo/'train/mice1/session1.npz',134)['X']
    rng=np.random.default_rng(75)
    x=np.resize(demo,(48,3,16)).astype('f')
    a=whiten(x,x[:,:1])
    logits=[rng.normal(size=(48,48)).astype('f') for _ in range(2)]
    for probs in joint(logits,[a,a])[:2]:
        assert all(np.isfinite(p).all() for p in probs)
    for f in range(4):run(f)
