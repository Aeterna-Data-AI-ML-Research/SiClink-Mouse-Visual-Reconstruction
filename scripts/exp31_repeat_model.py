"""Discriminative single-trial spike retrieval with repeat positives and likelihood negatives."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.run_exp29_gain39_timing import gain_ll
from siclink.exp28_krr_assign.features import assign,krr,reliability


class SpikeEncoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n_features,640),nn.LayerNorm(640),nn.GELU(),
                               nn.Dropout(.15),nn.Linear(640,128))

    def forward(self,x):
        return F.normalize(self.net(x),dim=-1)


def smoke(demo):
    x=torch.tensor(demo,dtype=torch.float32)
    model=SpikeEncoder(x.shape[-1])
    a=model(x)
    loss=F.cross_entropy(a@model(x).T/.1,torch.arange(len(x)))
    loss.backward()
    assert torch.isfinite(loss)


def train_encoder(fit,kernel,device):
    torch.manual_seed(31)
    rng=np.random.default_rng(31)
    sessions,hard=[],[]
    for trials in fit:
        x=2*np.sqrt(trials+.375)
        mu=x.mean((0,1))
        sd=np.maximum(x.std((0,1)),.15)
        sessions.append(((x-mu)/sd).astype('f'))
        per_repeat=[]
        for r in range(3):
            source=np.delete(trials,r,axis=1)
            m=source.mean(1)
            rate=krr(m,kernel)[0]
            w=reliability(m,source[:,0],kernel,power=.5)
            scores=gain_ll(trials[:,r],rate,w)
            np.fill_diagonal(scores,-np.inf)
            per_repeat.append(np.argpartition(-scores,99,axis=1)[:,:100])
        hard.append(np.stack(per_repeat,axis=1))
    hard=np.stack(hard)
    data=torch.tensor(np.stack(sessions),device=device)
    model=SpikeEncoder(data.shape[-1]).to(device)
    params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert params>=300000
    opt=torch.optim.AdamW(model.parameters(),lr=.0005,weight_decay=.01)
    n_sessions,n_glyphs,n_repeats,_=data.shape
    losses=[]
    for epoch in range(5):
        epoch_losses=[]
        for batch in np.array_split(rng.permutation(n_sessions*n_glyphs*n_repeats),170):
            s,g,r=np.unravel_index(batch,(n_sessions,n_glyphs,n_repeats))
            other=(r+rng.integers(1,3,len(r)))%3
            negatives=hard[s[:,None],g[:,None],r[:,None],rng.integers(100,size=(len(s),4))]
            anchor=model(data[s,g,r])
            positive=model(data[s,g,other])
            negative=model(data[s[:,None],negatives,other[:,None]])
            # Distinct-glyph in-batch positives supply ordinary negatives too.
            logits=anchor@positive.T
            duplicates=(g[:,None]==g[None,:]) & ~np.eye(len(g),dtype=bool)
            logits=logits.masked_fill(torch.as_tensor(duplicates,device=device),-1e4)
            logits=torch.cat((logits,(anchor[:,None]*negative).sum(-1)),dim=1)/.10
            loss=F.cross_entropy(logits,torch.arange(len(g),device=device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_losses.append(loss.detach())
        losses.append(float(torch.stack(epoch_losses).mean().cpu()))
        print('epoch',epoch+1,'loss',round(losses[-1],4),flush=True)
    return model.eval(),params,losses


def retrieve(fit,held,kernel,ids):
    torch.set_num_threads(4)
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    model,params,losses=train_encoder(fit,kernel,device)
    means=[x.mean(1) for x in fit]
    gains=[m.mean(0) for m in means]
    pooled=krr(np.mean([m/np.maximum(g,.001) for m,g in zip(means,gains)],axis=0),kernel)[0]
    preds=[[],[]]
    hits=[]
    for train,obs,m,g in zip(fit,held,means,gains):
        base=gain_ll(obs,.5*(krr(m,kernel)[0]+pooled*g),reliability(m,train[:,0],kernel,power=.5))
        x=2*np.sqrt(train+.375)
        mu=x.mean((0,1))
        sd=np.maximum(x.std((0,1)),.15)
        with torch.no_grad():
            templates=model(torch.as_tensor((x-mu)/sd,device=device)).mean(1)
            query=model(torch.as_tensor((2*np.sqrt(obs+.375)-mu)/sd,device=device))
            emb=(query@F.normalize(templates,dim=-1).T).cpu().numpy()
        # Fixed 25% neural score in row-standardized likelihood units.
        scaled=(emb-emb.mean(1,keepdims=True))/np.maximum(emb.std(1,keepdims=True),1e-6)
        fused=base+.3333333333*scaled*base.std(1,keepdims=True)
        brank=1+(base>np.diag(base)[:,None]).sum(1)
        erank=1+(emb>np.diag(emb)[:,None]).sum(1)
        frank=1+(fused>np.diag(fused)[:,None]).sum(1)
        hits.append(np.stack((brank<=100,erank<=100,(brank<=100)|(erank<=100),
                              brank<=200,frank<=100),axis=1))
        for arm,matrix in zip(preds,(base,fused)):
            arm.extend(ids[assign(matrix)])
    recall=np.concatenate(hits).mean(0)
    return preds,dict(device=device,params=params,losses=losses,
                      recall=dict(zip(('base100','encoder100','union','base200','fused100'),recall)))
