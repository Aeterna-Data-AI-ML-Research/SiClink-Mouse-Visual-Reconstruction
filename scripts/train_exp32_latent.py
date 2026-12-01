"""Learn a visual metric by predicting population factors reproducible across spike repeats."""
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.linalg import eigh
from scripts.run_exp32_overnight import session_cubes,rich_features
from scripts.run_exp29_gain39_timing import load_train
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


def factors(samples):
    # Each input has glyph × repeat × channel structure. Whiten trial noise,
    # then retain directions with the largest repeat-reproducible variance.
    x=2*np.sqrt(samples.astype('d')+.375)
    x-=x.mean((0,1))
    scale=np.maximum(x.std((0,1)),.08)
    x/=scale
    mean=x.mean(1)
    res=(x-mean[:,None]).reshape(-1,x.shape[-1])
    noise=res.T@res/(len(x)*(x.shape[1]-1))
    cov=.6*noise+.4*np.diag(np.diag(noise))+.1*np.eye(len(noise))
    total=mean.T@mean/len(x)
    val,vec=eigh(total,cov,subset_by_index=(len(cov)-24,len(cov)-1))
    z=x@vec
    # Small measured eigenvalues have greater noise-to-signal ratio.
    z*=np.sqrt(np.maximum(val-1/x.shape[1],.01))/np.maximum(val,.01)
    return z.astype('f')


class VisualMetric(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__()
        self.body=nn.Sequential(nn.Linear(inputs,512),nn.LayerNorm(512),nn.GELU(),
                                nn.Dropout(.16),nn.Linear(512,512),nn.LayerNorm(512),nn.GELU(),
                                nn.Dropout(.16),nn.Linear(512,outputs))
        self.skip=nn.Linear(inputs,outputs,bias=False)

    def forward(self,x):
        return self.skip(x)+self.body(x)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,required=True)
    args=parser.parse_args()
    paths=load_paths()
    out=paths.runs/'exp32_latent'/f'f{args.fold}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'embedding.npy').exists():
        return
    assert torch.backends.mps.is_available()
    device='mps'
    seed=3231
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    demo=load_train(paths.demo)
    dx=next(iter(demo.values()))['X']
    smoke=VisualMetric(dx.shape[1],24).to(device)
    smoke(torch.as_tensor(dx[:4],dtype=torch.float32,device=device)).sum().backward()
    pics=np.load(paths.official/'train/pictures.npz')['images']
    split=make_fold_splits(pics,seed=0)[args.fold]
    ids=split.seen_targets
    assert (len(ids),len(split.unseen_targets),3*len(ids))==(2408,340,7224)
    f=rich_features((pics>=128).astype('f'))
    f=(f-f[ids].mean(0))/(f[ids].std(0)+1e-5)
    f=np.clip(f,-6,6)
    blocks=load_train(paths.official)
    groups=[]
    for mouse in ('mice1','mice2'):
        sessions=session_cubes(blocks,mouse,split,len(pics))
        groups.extend(factors(s[ids,:3]) for s in sessions[:3])
    targets=np.concatenate(groups,axis=2)
    x=torch.tensor(f,dtype=torch.float32,device=device)
    fit_x=x[torch.as_tensor(ids,device=device)]
    y=torch.tensor(targets,dtype=torch.float32,device=device)
    y_mean=y.mean(1)
    model=VisualMetric(x.shape[1],y.shape[-1]).to(device)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params>=300000
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.03)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.00004)
    snapshots=[]
    with (out/'training.jsonl').open('w') as log:
        log.write(json.dumps(dict(params=params,device=device,seed=seed))+'\n')
        for epoch in range(1,61):
            model.train()
            losses=[]
            for batch in np.array_split(rng.permutation(len(ids)),24):
                pred=model(fit_x[batch])
                yb=y_mean[batch]
                # Repeat choice is independent across stimuli to prevent memorizing a session state.
                target=y[batch,rng.integers(3,size=len(batch))]
                logits=F.normalize(pred)@F.normalize(target).T/.09
                labels=torch.arange(len(batch),device=device)
                loss=F.mse_loss(pred,yb)+.12*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))/2
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            scheduler.step()
            value=float(torch.stack(losses).mean().cpu())
            assert np.isfinite(value)
            log.write(json.dumps(dict(epoch=epoch,loss=value))+'\n')
            log.flush()
            if epoch in (20,40,60):
                model.eval()
                with torch.no_grad():
                    snapshots.append(torch.cat([model(b).cpu() for b in x.split(128)]).numpy())
    temp=out/'embedding.tmp.npy'
    np.save(temp,np.mean(snapshots,axis=0))
    temp.replace(out/'embedding.npy')


if __name__=='__main__':
    main()
