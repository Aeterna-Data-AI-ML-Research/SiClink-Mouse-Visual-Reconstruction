"""Single-trial spatial reconstruction and gallery retrieval, independent of exp70."""
import json
from scripts.exp77_exact import batch_score, score_choices
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.ndimage import gaussian_filter
from scipy.special import softmax
from scripts.exp70_union_reranker import (RUNS,load_paths,make_fold_splits,prepare_stimuli,
 corrected_utility,ExactPairOCFMemo,read_recording,episodes,train_model,ranker,posterior,rescore,
 neural_features,eval_ocf_closed_bank,paired_sample_bootstrap_z)
from siclink.metrics import eval_ocf_uint8
OUT=RUNS/'exp77_independent_decoders'


def targets(images):
    ink=images.astype('f')/255
    channels=[ink]
    for sigma in (1.,3.):
        gx=gaussian_filter(ink,(0,sigma,sigma),order=(0,0,1))
        gy=gaussian_filter(ink,(0,sigma,sigma),order=(0,1,0))
        channels.extend(sigma*np.abs(dx*gx+dy*gy) for dx,dy in [(1,0),(.707,.707),(0,1),(.707,-.707)])
    return np.stack([c.reshape(len(c),16,4,16,4).mean((2,4)) for c in channels],1).reshape(len(ink),-1)


class Spatial(nn.Module):
    def __init__(self,widths,length):
        super().__init__()
        self.units=nn.ModuleDict({str(w):nn.Linear(w,384) for w in set(widths)})
        self.decoder=nn.Sequential(nn.LayerNorm(384),nn.GELU(),nn.Dropout(.35),
                                   nn.Linear(384,320),nn.LayerNorm(320),nn.GELU(),nn.Linear(320,length))
    def forward(self,x):
        return self.decoder(self.units[str(x.shape[-1])](x))


def learn(blocks,y,repeats,seed):
    torch.manual_seed(seed)
    net=Spatial([z.shape[-1] for z in blocks],y.shape[1])
    assert sum(p.numel() for p in net.parameters())>=300000
    opt=torch.optim.AdamW(net.parameters(),lr=.00045,weight_decay=.03)
    scaled=[];stats=[]
    for z in blocks:
        a=z[:,repeats]
        mu=a.mean((0,1));sd=np.maximum(.12,a.std((0,1)))
        scaled.append(torch.from_numpy((a-mu)/sd));stats.append((mu,sd))
    vec=torch.from_numpy(y)
    for epoch in range(7):
        total=0.
        for i in torch.randperm(len(blocks)):
            a=scaled[i]
            for ix in torch.randperm(len(y)).split(128):
                r=torch.randint(len(repeats),(len(ix),))
                pred=net(a[ix,r])
                loss=F.mse_loss(pred,vec[ix])
                opt.zero_grad();loss.backward();opt.step()
                total+=loss.item()
        if epoch in (0,6):print('spatial epoch',epoch+1,total,flush=True)
    return net.eval(),stats


def spatial_output(net,z,stats,y,mu,sd,ink_density):
    with torch.no_grad():
        h=net(torch.from_numpy((z-stats[0])/stats[1])).numpy()
    ink=(h*sd+mu)[:,:256].reshape(-1,1,16,16)
    high=F.interpolate(torch.from_numpy(ink),scale_factor=4,mode='bilinear',align_corners=False).numpy()[:,0]
    # Match the training gallery's average ink density. No held-out glyph label is needed.
    threshold=np.quantile(high,1-ink_density,axis=(1,2))[:,None,None]
    rendered=np.uint8(high>=threshold)*255
    # Standardized spatial-field similarity, including both scales and four orientations.
    a=h/np.maximum(np.linalg.norm(h,axis=1,keepdims=True),1e-6)
    b=y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-6)
    return rendered,posterior(a@b.T,.36)


def gate_features(p,other,baseid,altid):
    rows=np.arange(len(p))
    return np.stack([p.max(1),other.max(1),p[rows,altid],other[rows,baseid],
                     np.sqrt(p*other).sum(1),p[rows,baseid],other[rows,altid],
                     (baseid==altid).astype('f')],1)


def run(f, diagnostics_only=False):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images']
    pix=np.uint8(img>=128)*255
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets;n=len(ids)
    assert (len(sp.unseen_targets),n,3*n)==(340,2408,7224)
    rawtargets=targets(pix[ids])
    mu=rawtargets.mean(0);sd=np.maximum(.02,rawtargets.std(0))
    y=(rawtargets-mu)/sd;density=pix[ids].mean()/255
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    u=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy')
    with np.load(RUNS/'exp43_matrix_completion'/f'correction_f{f}.npz') as z:utility=corrected_utility(u,dict(z))
    # Exactly reproduce the exp70 ink normalization units/order.
    ink=pix[ids].reshape(n,16,4,16,4).mean((2,4)).reshape(n,-1).astype('f')
    ink-=ink.mean(0);ink=torch.from_numpy(16*ink/np.maximum(np.linalg.norm(ink,axis=1,keepdims=True),1e-8))
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    blocks=[];raws=[]
    for mouse in ('mice1','mice2'):
        raw=[read_recording(root,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in sp.train_sessions]
        raws.append(raw);blocks.extend(neural_features(x) for x in raw)
    memo=ExactPairOCFMemo(RUNS/'exp70_union_reranker'/f'pairs_f{f}.npz');memo.path=OUT/f'pairs_f{f}.npz'
    if memo.path.exists() and not diagnostics_only:
        memo.load()
    # Learn a selector using inner repeat 3, where source-only likelihood is the incumbent surrogate.
    if not diagnostics_only:
        inner,innerstats=learn(blocks,y,[0,1],770+f)
        xs=[];deltas=[]
        for m,raw in enumerate(raws):
            for j,(_,_,base) in enumerate(episodes([a[:,:2] for a in raw],[a[:,2:3] for a in raw],kernel)):
                k=3*m+j
                checkpoint=OUT/f't3_inner{f}_{k}.npz'
                if checkpoint.exists():
                    with np.load(checkpoint) as z:
                        xs.append(z['x']);deltas.append(z['y'])
                    continue
                direct,p=spatial_output(inner,blocks[k][:,2],innerstats[k],y,mu,sd,density)
                a=(base@utility.T).argmax(1);b=(p@utility.T).argmax(1)
                (control, gallery_score), image_score = score_choices([ids[a], ids[b]], ids, pix, memo, direct)
                xs.append(gate_features(base,p,a,b))
                deltas.append(np.stack([gallery_score-control, image_score-control],1))
                np.savez_compressed(checkpoint, x=xs[-1], y=deltas[-1])
                print('scored inner', f, k, flush=True)
        gate=make_pipeline(StandardScaler(),Ridge(alpha=200)).fit(np.concatenate(xs),np.concatenate(deltas))
    net,stats=learn(blocks,y,[0,1,2],770+f)
    diagnostics=[]
    scores=[]
    for m,raw in enumerate(raws):
        mouse=f'mice{m+1}';seed=690+2*f+m+1
        train=[a[:,:3] for a in raw]
        model=ranker(train,kernel,ink,seed+1000)
        retriever,_=train_model(train,kernel,ink,seed)
        with np.load(RUNS/'exp70_union_reranker'/f'f{f}_{mouse}.npz') as z:
            old=z['score'];oldpred=z['pred'];in100=z['new']
        for j,(q,g,base) in enumerate(episodes(train,[a[:,3:4] for a in raw],kernel)):
            checkpoint=OUT/f't3_outer{f}_{3*m+j}.npz'
            if not diagnostics_only and checkpoint.exists():
                with np.load(checkpoint) as z:
                    diagnostics.append(z['diagnostics'])
                    scores.append(z['scores'])
                continue
            with torch.no_grad():other=posterior(retriever(q,g,ink).numpy(),.36)
            p,_=rescore(model,base,other,q.numpy(),g.numpy())
            a=(p@utility.T).argmax(1)
            sl=slice(j*n,(j+1)*n)
            np.testing.assert_array_equal(ids[a],oldpred[sl])
            k=3*m+j
            direct,spatial=spatial_output(net,blocks[k][:,3],stats[k],y,mu,sd,density)
            b=(spatial@utility.T).argmax(1)
            fused=softmax(.9*np.log(np.maximum(p,1e-30))+.1*np.log(np.maximum(spatial,1e-30)),axis=1)
            c=(fused@utility.T).argmax(1)
            def hit(probability):
                return (np.argpartition(probability, -100, axis=1)[:, -100:]
                        == np.arange(n)[:, None]).any(1)
            np.testing.assert_array_equal(hit(p), in100[sl])
            diagnostics.append(np.column_stack([p.max(1), spatial.max(1), hit(p), hit(spatial), hit(fused)]))
            if diagnostics_only:
                continue
            (gallery_score, blend_score), image_score = score_choices([ids[b], ids[c]], ids, pix, memo, direct)
            values=np.stack([old[sl],gallery_score,image_score],1)
            gain=gate.predict(gate_features(p,spatial,a,b))
            pick=np.column_stack([np.zeros(n),gain]).argmax(1)
            scores.append(np.column_stack([values,blend_score,values[np.arange(n),pick],values.max(1),~in100[sl]]))
            np.savez_compressed(checkpoint, diagnostics=diagnostics[-1], scores=scores[-1])
            print('scored outer', f, 3*m+j, flush=True)
        print('complete',f,mouse,flush=True)
    np.savez_compressed(OUT/f"t3_diagnostics{f}.npz", values=np.concatenate(diagnostics))
    if diagnostics_only:
        return
    vals=np.concatenate(scores)
    np.savez_compressed(OUT/f't3_f{f}.npz',values=vals)
    result={}
    for i,key in enumerate(['control','gallery','direct','fusion','selector','oracle']):
        a=vals[:,i];b=vals[:,0];miss=vals[:,-1].astype(bool)
        result[key]=dict(ocf=float(a.mean()),miss=float(a[miss].mean()),n_miss=int(miss.sum()),
                         **paired_sample_bootstrap_z(a.reshape(6,n).mean(0),b.reshape(6,n).mean(0),seed=77+f))
    (OUT/f't3_f{f}.json').write_text(json.dumps(result,indent=2))
    print(f,result,flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    torch.set_num_threads(4)
    raw=load_block(load_paths().demo/'train/mice1/session1.npz',134)['X']
    x=np.resize(raw,(30,2,536)).astype('f')
    pics=np.random.default_rng(77).integers(2,size=(30,64,64),dtype='B')*255
    t=targets(pics);net,stats=learn([x],t,[0,1],77)
    im,_=spatial_output(net,x[:,0],stats[0],t,t.mean(0),t.std(0),.25)
    assert np.isfinite(batch_score(im[:2],pics[:2])).all()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--folds', type=int, nargs='+', choices=(0, 1), default=[0, 1])
    parser.add_argument('--diagnostics-only', action='store_true')
    args = parser.parse_args()
    for f in args.folds:
        run(f, diagnostics_only=args.diagnostics_only)
