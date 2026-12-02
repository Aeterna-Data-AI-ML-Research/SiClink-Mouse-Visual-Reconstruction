"""Transfer test on two disjoint, font-rendered validation galleries."""
import hashlib,json
import numpy as np
from scripts.exp56_render_eval import (RUNS,load_paths,sources,make_kernel,rich_features,spatial_operators,
    pair_utility_matrix,ExactPairOCFMemo,eval_ocf_closed_bank,read_recording,latency_features,counts,estimates,
    SpatialEvidence,refine_unseen,posterior,paired_sample_bootstrap_z)
from scripts.exp75_multiview import OUT,whiten,joint,neural_features,zrow
RENDER=RUNS/'exp56_render_transfer'


def run(f,stable=False,supervised=False):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images'];pix=((img>=128)*255).astype('B')
    groups=sources(img);u=groups[f-4];ids=np.setdiff1d(np.arange(len(img)),u)
    assert (len(u),len(ids))==(340,2408)
    with np.load(RENDER/'rendered.npz') as z:
        assert np.array_equal(z['ids'],np.concatenate(groups))
        rend=z['published'][(f-4)*340:(f-3)*340]
    bank=np.concatenate([pix,rend]);unknown=np.arange(len(pix),len(bank))
    xy=bank.astype('f')/255
    kernel=make_kernel(rich_features(xy),ids,unknown)
    ops=spatial_operators(xy,ids,unknown,kernel)
    with np.load(RUNS/'exp44_unseen_utility'/f'forest_f{f}.npz') as z: util=pair_utility_matrix(rend,dict(z))
    blocks=json.loads((root/'catalog.json').read_text())['blocks']
    fingerprint=hashlib.sha256(rend.tobytes()).hexdigest()[:12]
    memo=ExactPairOCFMemo(RENDER/f'pairs_{f}_{fingerprint}.npz')
    memo.path=OUT/f'render_pairs_{f}.npz'
    # Deliberately use separate ids for prediction render and truth even on a correct pick.
    perfect=eval_ocf_closed_bank(unknown,u,bank,memo,n_workers=6)
    views=[];logits=[];truths=[]; splits=[]
    match_sources=[];match_queries=[]
    for mi,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in blocks if e['split']=='train' and (e['mouse'],e['session'])==(mouse,f'session{d}')))[0] for d in range(1,5)]
        tr=[x[ids] for x in raw];profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in tr]
        ords=[np.random.default_rng(3200+100*f+10*mi+i).permutation(340) for i in range(4)]
        truth=u[ords];queries=[x[t] for x,t in zip(raw,truth)]
        fit=[latency_features(x,p) for x,p in zip(tr,profiles)];old=[counts(x) for x in tr]
        q=[latency_features(x,p) for x,p in zip(queries,profiles)];oq=[counts(x) for x in queries]
        r,w,_=estimates(fit,kernel,None);br,bw,_=estimates(old,kernel,None)
        model=SpatialEvidence(fit,kernel,ops)
        aux=[model.score(x,i,w[i],True) for i,x in enumerate(q)]
        _,ls=refine_unseen([x.sum(1) for x in q],r,w,aux,4,True)
        chosen=np.concatenate([np.argmax(posterior(x,.22)@util.T,axis=1) for x in ls])
        with np.load(RENDER/f'published_f{f}_{mouse}.npz') as z:
            np.testing.assert_array_equal(chosen,z['pred'])
            np.testing.assert_array_equal(truth.ravel(),z['truth'])
        if stable:
            for x,query in zip(tr,queries):
                source=neural_features(x)
                splits.append([whiten(source,neural_features(query[:,h::2])) for h in (0,1)])
        if supervised:
            match_sources.extend(neural_features(x) for x in tr)
            match_queries.extend(neural_features(x) for x in queries)
        views.extend(whiten(neural_features(x),neural_features(y)) for x,y in zip(tr,queries))
        logits.extend(ls)
        truths.extend(truth)
    if supervised:
        from scripts.exp76_match import evaluate
        return evaluate(logits,match_sources,match_queries,pix[ids],truths,bank,unknown,util,memo,f)
    if stable:
        from scripts.exp75_stable_links import evaluate
        return evaluate(logits,splits,truths,bank,u,unknown,util,memo,f)
    direct,sync,links=joint(logits,views)
    truth=np.stack(truths)
    aligned=np.mean([zrow(l)[np.argsort(t)] for l,t in zip(logits,truth)],axis=0)
    oracle=[posterior(aligned[np.argsort(np.argsort(t))],.22) for t in truth]
    result=dict(pair_matching_accuracy=float(np.mean([(truth[j][s.argmax(1)]==truth[i]).mean()
                                                      for (i,j),s in links.items()])))
    samples={}
    for name,ps in dict(control=[posterior(l,.22) for l in logits],neural_links=direct,joint=sync,oracle_alignment=oracle).items():
        choice=np.stack([(p@util.T).argmax(1) for p in ps])
        score=eval_ocf_closed_bank(unknown[choice],truth,bank,memo,n_workers=5).reshape(truth.shape)
        grouped=np.take_along_axis(score,np.argsort(truth,axis=1),axis=1).mean(0)
        samples[name]=grouped
        result[name]=dict(ocf=float(grouped.mean()),accuracy=float((u[choice]==truth).mean()),
                          **paired_sample_bootstrap_z(grouped,samples['control'],seed=75+f))
    np.savez_compressed(OUT/f'scores_f{f}.npz',**samples)
    (OUT/f'f{f}.json').write_text(json.dumps(result,indent=2))
    print(f,{k:round(v['delta_mean'],3) for k,v in result.items() if isinstance(v,dict)},flush=True)

if __name__=='__main__':
    for f in (4,5):run(f)
