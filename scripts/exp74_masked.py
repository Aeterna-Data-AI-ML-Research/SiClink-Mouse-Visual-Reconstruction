"""Masked-patch pretraining on the source glyphs of each outer fold."""
from scripts.exp73_t1 import (json,torch,nn,np,RUNS,load_paths,make_fold_splits,pair_utility_matrix,
    make_kernel,rich_features,spatial_operators,read_recording,time_bank,SpatialEvidence,krr,reliability,
    refine_unseen,add_evidence,posterior,ExactPairOCFMemo,eval_ocf_closed_bank,paired_sample_bootstrap_z,encode)
OUT=RUNS/'exp74_repeat_evidence'


def masked_pretrain(core,known):
    decoder=nn.Linear(192,256)
    opt=torch.optim.AdamW([*core.parameters(),*decoder.parameters()],lr=.0008,weight_decay=.02)
    for epoch in range(12):
        for batch in torch.randperm(len(known)).split(128):
            glyph=known[batch]
            patch=(torch.rand(len(batch),1,8,8)<.40).float()
            mask=patch.repeat_interleave(8,2).repeat_interleave(8,3)
            target=nn.functional.avg_pool2d(glyph,4).flatten(1)
            selected=nn.functional.avg_pool2d(mask,4).flatten(1)
            logits=decoder(core(glyph*(1-mask)))
            error=nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')
            loss=(selected*error).sum()/selected.sum().clamp_min(1)
            opt.zero_grad()
            loss.backward()
            opt.step()


def run(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images']
    pix=((img>=128)*255).astype('B')
    bank=pix.astype('f')/255
    images=torch.from_numpy(bank[:,None])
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
    targets=[]; mice=[]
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
        obs=[]
        for x,y in zip(fit,queries):
            z=np.sqrt(x+.375).mean(1)
            mu=z.mean(0);sd=np.maximum(z.std(0),.1)
            targets.append(torch.tensor((z-mu)/sd,dtype=torch.float))
            obs.append((np.sqrt(y+.375).mean(1)-mu)/sd)
        with np.load(ctrl/f't0.22_f{f}_{mouse}.npz') as z:
            pred=u[np.concatenate([(posterior(l,.22)@util.T).argmax(1) for l in ls])]
            np.testing.assert_array_equal(pred,z['pred'])
            mice.append((obs,ls,truth,z['scores']))
    shared=encode(images,ids,u,targets,730+f)
    pretrained=encode(images,ids,u,targets,730+f,masked_pretrain)
    for name,templates in [('random',shared),('masked',pretrained)]:
        groups=[]
        for j,(obs,ls,truth,base) in enumerate(mice):
            outputs=[]
            for i,(q,l) in enumerate(zip(obs,ls)):
                t=templates[3*j+i]
                signal=q@t.T-.5*(t*t).sum(1)
                outputs.extend(u[(posterior(add_evidence(l,signal,.25),.22)@util.T).argmax(1)])
            scores=eval_ocf_closed_bank(outputs,truth.ravel(),pix,memo,n_workers=5).reshape(truth.shape)
            scores=np.take_along_axis(scores,np.argsort(truth,axis=1),axis=1).mean(0)
            groups.append((scores,base))
        a,b=np.mean(groups,axis=0)
        r=dict(candidate=float(a.mean()),control=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=73))
        np.savez_compressed(OUT/f'{name}_t1_f{f}.npz',score=a,control=b)
        (OUT/f't1_{name}_f{f}.json').write_text(json.dumps(r,indent=2))
        print(name,f,r,flush=True)



if __name__=='__main__':
    torch.set_num_threads(4)
    from siclink.exp28_krr_assign.baseline import load_block
    labels=load_block(load_paths().demo/'train/mice1/session1.npz',134)['X']
    encode(torch.zeros(20,1,64,64),np.arange(16),np.arange(16,20),
           [torch.tensor(np.resize(labels,(16,labels.shape[-1])),dtype=torch.float)],73,masked_pretrain)
    for fold in range(4):run(fold)
