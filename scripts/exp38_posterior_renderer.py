"""Learn a restricted grayscale image correction from out-of-fit glyph posteriors."""
import argparse
import json
import multiprocessing as mp
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import maximum_filter

from scripts.exp32_expected_ocf import posterior
from scripts.exp32_promoted import read_recording,latency_features,prepare_stimuli
from scripts.exp35_residual_metric import view
from scripts.exp37_stroke_strength import exact_pair
from scripts.supervise_exp32 import RUNS
from siclink.paired_gate import paired_sample_bootstrap_z
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def conv(in_channels,out_channels,stride=1):
    return nn.Sequential(nn.Conv2d(in_channels,out_channels,3,stride,1,bias=False),
                         nn.GroupNorm(8,out_channels),nn.SiLU())


class Renderer(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Sequential(conv(5,32,2),conv(32,32))
        self.second=nn.Sequential(conv(32,64,2),conv(64,64))
        self.core=nn.Sequential(conv(64,128,2),conv(128,128),conv(128,128))
        self.up2=nn.Sequential(conv(128+64,64),conv(64,64))
        self.up1=nn.Sequential(conv(64+32,48),conv(48,32))
        self.out=nn.Conv2d(32+5,1,3,padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias,-3.0)

    def forward(self,x):
        a=self.first(x)
        b=self.second(a)
        c=self.core(b)
        def up(t):
            return F.interpolate(t,scale_factor=2,mode='bilinear',align_corners=False)
        y=self.up2(torch.cat([up(c),b],1))
        y=self.up1(torch.cat([up(y),a],1))
        gate=.65*torch.sigmoid(self.out(torch.cat([up(y),x],1)))
        # Keep crisp high-confidence predictions close to their original values.
        gate=gate*(1-.65*x[:,4:5])
        base=x[:,:1]
        return base+(1-2*base)*gate


def edge_filters():
    coords=np.arange(-4,5)
    y,x=np.meshgrid(coords,coords,indexing='ij')
    result=[]
    for sigma in [1.,2.]:
        gaussian=np.exp(-(x*x+y*y)/(2*sigma*sigma))
        for angle in np.arange(4)*np.pi/4:
            t=x*np.cos(angle)+y*np.sin(angle)
            filt=(t*t/sigma**2-1)*gaussian
            filt-=filt.mean()
            result.append(filt/np.sum(np.abs(filt)))
    return torch.tensor(np.stack(result)[:,None],dtype=torch.float32,device='mps')


def loss_func(output,truth,filters):
    yp=F.conv2d(output,filters,padding=4)
    yt=F.conv2d(truth,filters,padding=4)
    # Signed-edge soft Dice with one-pixel tolerance; exact OCF is reserved for outer validation.
    a=torch.cat([F.relu(yp),F.relu(-yp)],1)
    b=torch.cat([F.relu(yt),F.relu(-yt)],1)
    cap=F.max_pool2d(b,3,stride=1,padding=1)
    shared=torch.minimum(a,cap)
    # Global contour and pixel fidelity keep the output anchored to interpretable glyphs.
    edge=1-2*(shared*b).sum((1,2,3))/(a.square().sum((1,2,3))+b.square().sum((1,2,3))+1e-5)
    ink=1-2*(output*truth).sum((1,2,3))/(output.square().sum((1,2,3))+truth.square().sum((1,2,3))+1e-5)
    return (.8*edge+.2*ink).mean()


def inputs(l,atlas,dilated):
    p=posterior(l,.20)
    top=np.argpartition(p,-min(24,len(p)),axis=1)[:,-min(24,len(p)):]
    ids=atlas.choose(l)
    base=atlas.bank()[ids]
    result=np.empty((len(p),5,64,64),dtype='B')
    result[:,0]=base
    for row,idx in enumerate(top):
        weights=p[row,idx]
        weights=weights/weights.sum()
        result[row,1]=np.rint(np.einsum('i,ijk->jk',weights,atlas.pixels[idx]))
        result[row,2]=np.rint(np.einsum('i,ijk->jk',weights,dilated[idx]))
        result[row,3]=atlas.pixels[idx[weights.argmax()]]
        result[row,4].fill(round(255*float(p[row].max())))
    return result


def recordings(paths,split,ids,mouse):
    entries=json.loads((paths.official/'catalog.json').read_text())['blocks']
    raw=[read_recording(paths.official,next(e for e in entries if e['split']=='train' and
         (e['mouse'],e['session'])==(mouse,n)))[0][ids] for n in [*split.train_sessions,split.heldout_session]]
    train=[x[:,:3] for x in raw[:3]]
    profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in train]
    fit=[latency_features(x,p) for x,p in zip(train,profiles)]
    held=latency_features(raw[-1],np.mean(profiles,axis=0))
    one=[latency_features(x[:,3:4],p) for x,p in zip(raw[:3],profiles)]
    return fit,held,one


def training_contexts(fit,kernel):
    for si,x in enumerate(fit):
        yield 't2',view(fit[:si]+fit[si+1:],x,kernel,None)[2]
    for si,x in enumerate(fit):
        rep=si%3
        train=[np.delete(v,rep,axis=1) for v in fit]
        yield 't3',view(train,x[:,rep:rep+1],kernel,si)[2]


def run(fold,tasks):
    paths=load_paths()
    out=RUNS/'exp38_posterior_renderer'
    directory=out/f'f{fold}'
    directory.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(38)
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available()
    device='mps'
    model=Renderer().to(device)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params>=300000
    demo=np.load(paths.demo/'train/pictures.npz')['images'][:2]
    a=torch.as_tensor(np.repeat(demo[:,None],5,axis=1),device=device).float()/255
    loss_func(model(a),a[:,:1],edge_filters()).backward()
    model.zero_grad(set_to_none=True)
    pics=np.load(paths.official/'train/pictures.npz')['images']
    pixels=((pics>=128)*255).astype('B')
    sp=make_fold_splits(pics,seed=0)[fold]
    ids=sp.seen_targets
    assert (len(sp.unseen_targets),len(ids),3*len(ids))==(340,2408,7224)
    kernel,atlas=prepare_stimuli(pixels[ids],pixels[sp.unseen_targets])
    dilated=maximum_filter(atlas.pixels,size=(1,3,3))
    all_recordings=[recordings(paths,sp,ids,m) for m in ('mice1','mice2')]
    checkpoint=directory/'weights.pt'
    if not checkpoint.exists():
        # Allocate once. Each repeat/day context visits all glyphs exactly once.
        train_x=np.empty((len(ids)*12,5,64,64),dtype='B')
        pos=0
        for fit,_,_ in all_recordings:
            for training_task,logits in training_contexts(fit,kernel):
                sample=inputs(logits,atlas,dilated)
                if training_task=='t2':
                    from siclink.exp28_krr_assign.features import assign
                    sample[:,0]=atlas.pixels[assign(logits)]
                train_x[pos:pos+len(ids)]=sample
                pos+=len(ids)
        assert pos==len(train_x)
        truth_gpu=torch.as_tensor(atlas.pixels,device=device)
        filters=edge_filters()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.01)
        rng=np.random.default_rng(38)
        with (directory/'training.jsonl').open('w') as log:
            log.write(json.dumps(dict(params=params,seed=38,examples=len(train_x),device=device))+'\n')
            for epoch in range(4):
                losses=[]
                for batch in np.array_split(rng.permutation(len(train_x)),len(train_x)//64):
                    x=torch.as_tensor(train_x[batch],device=device).float()/255
                    target=truth_gpu[torch.as_tensor(batch%len(ids),device=device)][:,None].float()/255
                    loss=loss_func(model(x),target,filters)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                    optimizer.step()
                    losses.append(loss.detach())
                value=float(torch.stack(losses).mean().cpu())
                assert np.isfinite(value)
                log.write(json.dumps(dict(epoch=epoch+1,loss=value))+'\n')
                log.flush()
        temp=checkpoint.with_suffix('.tmp')
        torch.save(model.state_dict(),temp)
        temp.replace(checkpoint)
        del train_x
    else:
        model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
    model.eval()
    refroot=RUNS/'exp32_challenger'
    for task in tasks:
        dest=directory/f'{task}.json'
        if dest.exists():
            continue
        gains=[]
        for mi,(fit,held,one) in enumerate(all_recordings):
            infos=[(None,held)] if task=='t2' else list(enumerate(one))
            new=[]
            for si,q in infos:
                l=view(fit,q,kernel,si)[2]
                xx=inputs(l,atlas,dilated)
                if task=='t2':
                    # The released Task 2 output uses one-to-one assignment.
                    # Condition on the same candidate image that is being refined.
                    from siclink.exp28_krr_assign.features import assign
                    xx[:,0]=atlas.pixels[assign(l)]
                with torch.no_grad():
                    for b in np.array_split(xx,max(1,len(xx)//64)):
                        output=model(torch.as_tensor(b,device=device).float()/255)
                        new.append(output[:,0].mul(255).round().to(torch.uint8).cpu().numpy())
            images=np.concatenate(new)
            with np.load(refroot/f'{task}_latency_combo_f{fold}.npz') as ref:
                original=ref[f'scores{mi}']
                gt=pixels[ref[f'truth{mi}']]
            with mp.get_context('spawn').Pool(6) as pool:
                scores=np.array(pool.map(exact_pair,zip(images,gt),chunksize=12))
            a=scores.reshape(-1,len(ids)).mean(0)
            b=original.reshape(-1,len(ids)).mean(0)
            gains.append((a,b))
            print(task,mi,round(float((a-b).mean()),3),flush=True)
        a,b=np.mean(np.asarray(gains),axis=0)
        dest.write_text(json.dumps(dict(ocf=float(a.mean()),base=float(b.mean()),**paired_sample_bootstrap_z(a,b,seed=38)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fold',type=int,required=True)
    p.add_argument('--tasks',nargs='+',required=True)
    a=p.parse_args()
    run(a.fold,a.tasks)
