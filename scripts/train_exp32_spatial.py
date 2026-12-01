"""Local MPS glyph-to-rate spatial CNN, trained only on fold-eligible glyph repeats."""
import argparse
import json
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.run_exp29_gain39_timing import load_train
from scripts.run_exp32_overnight import session_cubes
from siclink.paths import load_paths
from siclink.validation import make_fold_splits


class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(width,width,3,padding=1,bias=False),nn.GroupNorm(8,width),nn.SiLU(),
                                nn.Conv2d(width,width,3,padding=1,bias=False),nn.GroupNorm(8,width))
    def forward(self,x):
        return F.silu(x+self.body(x))


class SpatialRate(nn.Module):
    def __init__(self,units,mean,width=96):
        super().__init__()
        self.core=nn.Sequential(nn.Conv2d(1,width,5,stride=2,padding=2),nn.GroupNorm(8,width),nn.SiLU(),
                                Residual(width),nn.AvgPool2d(2),Residual(width),Residual(width))
        self.mask=nn.Parameter(torch.randn(units,64)*.1)
        self.readout=nn.Parameter(torch.randn(units,6,width)/np.sqrt(width))
        self.adapt=nn.Parameter(torch.zeros(3,units,6,width))
        self.bias=nn.Parameter(torch.zeros(3,units,6))
        self.register_buffer('mean',mean)

    def forward(self,image):
        feat=self.core(F.avg_pool2d(image,2)).flatten(2)
        local=feat@self.mask.softmax(1).T
        z=torch.einsum('bcu,sutc->bsut',local,self.readout[None]+.25*self.adapt)
        return self.mean*(3*torch.tanh((z+self.bias)/3)).exp()


def receptive_prior(images, target):
    """Localize neurons from training stimulus/response covariance with ridge deconvolution."""
    from scripts.exp32_glyph_banks import edge_maps
    from scipy.linalg import solve
    # Estimate eight-by-eight position selectivity with four coarse orientation channels.
    maps=edge_maps(images)[:,::3].reshape(len(images),-1)
    maps=(maps-maps.mean(0))/(maps.std(0)+1e-5)
    y=target.mean(1)
    y=(y-y.mean(0))/(y.std(0)+.03)
    coef=solve(maps.T@maps + len(maps)*.2*np.eye(maps.shape[1]),maps.T@y.reshape(len(y),-1),assume_a='pos')
    weight=(coef.reshape(-1,64,y.shape[1],6)**2).sum((0,3)).T
    row,col=np.indices((8,8)).reshape(2,-1)
    peak=np.argmax(weight,axis=1)
    squared=(row-row[peak,None])**2+(col-col[peak,None])**2
    return torch.tensor(-squared/(2*1.5**2),dtype=torch.float32)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--epochs',type=int,default=180)
    parser.add_argument('--prior',action='store_true')
    args=parser.parse_args()
    paths=load_paths()
    directory='exp32_spatial_prior' if args.prior else 'exp32_spatial'
    out=paths.runs/directory/f'f{args.fold}_s{args.seed}'
    out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(args.seed)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    torch.set_num_threads(3)
    demo=load_train(paths.demo)
    demo_pics=np.load(paths.demo/'train/pictures.npz')['images']
    test=SpatialRate(4,torch.ones(1,3,4,6)).to(device)
    test(torch.tensor(demo_pics[:2,None]/255,dtype=torch.float32,device=device)).mean().backward()
    assert len(demo)>0
    pics=np.load(paths.official/'train/pictures.npz')['images']
    split=make_fold_splits(pics,seed=0)[args.fold]
    ids=split.seen_targets
    assert len(split.unseen_targets)==340 and len(ids)==2408 and 3*len(ids)==7224
    blocks=load_train(paths.official)
    targets=[]
    for mouse in ('mice1','mice2'):
        sessions=session_cubes(blocks,mouse,split,len(pics))
        means=np.stack([s[ids,:3].mean(1) for s in sessions[:3]],axis=1)
        targets.append(means.reshape(len(ids),3,-1,6))
    del sessions,blocks
    y=torch.tensor(np.concatenate(targets,axis=2),dtype=torch.float32,device=device)
    images=torch.tensor((pics[:,None]>=128).astype('f'),device=device)
    X=images[torch.tensor(ids,device=device)]
    mean=y.mean(0,keepdim=True).clamp(min=.015)
    model=SpatialRate(y.shape[2],mean).to(device)
    if args.prior:
        with torch.no_grad():
            model.mask.copy_(receptive_prior((pics[ids]>=128).astype('f'),np.concatenate(targets,axis=2)).to(device))
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params>=300000
    print(dict(fold=args.fold,seed=args.seed,params=params,device=str(device)),flush=True)
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.015)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=.000035)
    rng=np.random.default_rng(args.seed)
    ck=out/'checkpoint.pt'
    start=0
    if ck.exists():
        state=torch.load(ck,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        schedule.load_state_dict(state['schedule'])
        rng.bit_generator.state=state['rng']
        start=state['epoch']
    log=out/'training.jsonl'
    for epoch in range(start+1,args.epochs+1):
        model.train()
        losses=[]
        for batch in np.array_split(rng.permutation(len(ids)),38):
            xb=X[batch]; target=y[batch]
            rate=model(xb)
            loss=((rate-target*rate.log())/(mean+.1).sqrt()).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        val=float(torch.stack(losses).mean().cpu())
        if not np.isfinite(val):
            raise RuntimeError('non-finite loss')
        with log.open('a') as h:
            h.write(json.dumps(dict(epoch=epoch,loss=val,time=time.time()))+'\n')
        if epoch in (1,10,30,60,90,120,args.epochs):
            print(epoch,val,flush=True)
        if epoch in (30,90,args.epochs):
            model.eval()
            with torch.no_grad():
                rates=torch.cat([model(xb).cpu() for xb in images.split(64)]).numpy()
            np.save(out/f'rates_e{epoch}.npy',rates)
        if epoch%10==0 or epoch==args.epochs:
            tmp=ck.with_suffix('.tmp')
            torch.save(dict(epoch=epoch,model=model.state_dict(),optimizer=opt.state_dict(),
                            schedule=schedule.state_dict(),rng=rng.bit_generator.state),tmp)
            tmp.replace(ck)


if __name__=='__main__':
    main()
