"""Shared glyph-to-response encoder with mouse/session readouts."""
import json,sys
import torch
from torch import nn
import numpy as np
from scripts.exp52_unseen_time import (RUNS,load_paths,make_fold_splits,pair_utility_matrix,make_kernel,
    rich_features,spatial_operators,read_recording,time_bank,SpatialEvidence,krr,reliability,
    refine_unseen,add_evidence,posterior,ExactPairOCFMemo,eval_ocf_closed_bank,paired_sample_bootstrap_z)
OUT=RUNS/'exp73_evidence_ladder'


def encode(images,known,unknown,targets,seed,pretrain=None):
    torch.manual_seed(seed)
    core=nn.Sequential(nn.AvgPool2d(4),nn.Conv2d(1,24,3,padding=1),nn.GELU(),
                       nn.Conv2d(24,32,3,padding=1),nn.GELU(),nn.AvgPool2d(2),
                       nn.Flatten(),nn.Linear(2048,192),nn.LayerNorm(192),nn.GELU())
    heads=nn.ModuleList([nn.Linear(192,t.shape[1]) for t in targets])
    if pretrain is not None:
        with torch.random.fork_rng(devices=[]):
            pretrain(core,images[known])
    optimizer=torch.optim.AdamW([*core.parameters(),*heads.parameters()],lr=.0007,weight_decay=.02)
    assert sum(p.numel() for p in core.parameters())>300000
    for epoch in range(12):
        for ix in torch.randperm(len(known)).split(128):
            features=core(images[known[ix]])
            loss=torch.stack([(h(features)-y[ix]).square().mean() for h,y in zip(heads,targets)]).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        features=core(images[unknown])
        return [h(features).numpy() for h in heads]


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
    sep=sum([encode(images,ids,u,targets[j:j+3],730+f) for j in (0,3)],[])
    for name,templates in [('shared',shared),('separate',sep)]:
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
        (OUT/f't1_{name}_f{f}.json').write_text(json.dumps(r,indent=2))
        print(name,f,r,flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    from siclink.exp28_krr_assign.baseline import load_block
    labels=load_block(load_paths().demo/'train/mice1/session1.npz',134)['X'][:20]
    encode(torch.zeros(20,1,64,64),np.arange(16),np.arange(16,20),[torch.tensor(np.resize(labels,(16,labels.shape[-1])),dtype=torch.float)],73)
    for f in map(int,sys.argv[1:]):run(f)
