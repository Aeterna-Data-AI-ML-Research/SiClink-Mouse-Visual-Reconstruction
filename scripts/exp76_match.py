"""Contrastive cross-recording matching with visually hard training negatives."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.exp75_multiview import RUNS,neural_features,zrow,posterior,eval_ocf_closed_bank,paired_sample_bootstrap_z
OUT=RUNS/'exp76_supervised_match'


class Matcher(nn.Module):
    def __init__(self,widths):
        super().__init__()
        self.inputs=nn.ModuleDict({str(k):nn.Linear(k,512) for k in set(widths)})
        self.core=nn.Sequential(nn.LayerNorm(512),nn.GELU(),nn.Dropout(.25),nn.Linear(512,256),
                                nn.GELU(),nn.Linear(256,96))

    def forward(self,x):
        return F.normalize(self.core(self.inputs[str(x.shape[-1])](x)))


def train_matcher(sources,pictures,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    normalized=[];stats=[]
    for x in sources:
        mu=x.mean((0,1));sd=np.maximum(x.std((0,1)),.12)
        normalized.append(torch.from_numpy((x-mu)/sd))
        stats.append((mu,sd))
    n=len(pictures)
    image=pictures.reshape(n,16,4,16,4).mean((2,4)).reshape(n,-1).astype('f')
    image-=image.mean(0)
    image/=np.maximum(np.linalg.norm(image,axis=1,keepdims=True),1e-6)
    sim=image@image.T
    np.fill_diagonal(sim,-np.inf)
    k=min(20,n-1)
    hard=np.argpartition(sim,-k,axis=1)[:,-k:]
    net=Matcher([s.shape[-1] for s in sources])
    assert sum(p.numel() for p in net.parameters())>=300000
    opt=torch.optim.AdamW(net.parameters(),lr=.0006,weight_decay=.02)
    losses=[]
    for epoch in range(10):
        loss_sum=0.; batches=0
        for i in rng.permutation(len(sources)):
            j=rng.choice([idx for idx in range(len(sources)) if idx!=i])
            a,b=normalized[i],normalized[j]
            for anchor in np.array_split(rng.permutation(n),max(1,n//128)):
                ids=np.unique(np.r_[anchor,hard[anchor,rng.integers(k,size=len(anchor))]])
                def draw(x):
                    keep=rng.choice(x.shape[1],min(2,x.shape[1]),replace=False)
                    return x[ids][:,keep].mean(1)
                logits=12*net(draw(a))@net(draw(b)).T
                target=torch.arange(len(ids))
                loss=.5*(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))
                opt.zero_grad();loss.backward();opt.step()
                loss_sum+=loss.item();batches+=1
        losses.append(loss_sum/batches)
    print('training loss',losses[0],losses[-1],flush=True)
    return net.eval(),stats


@torch.no_grad()
def embed(net,x,mu,sd):
    return net(torch.from_numpy((x.mean(1)-mu)/sd)).numpy()


def evaluate(logits,sources,queries,pictures,truth,bank,actions,util,memo,f):
    net,stats=train_matcher(sources,pictures,760+f)
    views=[embed(net,x,*stat) for x,stat in zip(queries,stats)]
    truth=np.stack(truth)
    n=truth.shape[1]
    evidence=np.zeros_like(np.stack(logits))
    counts=np.zeros(truth.shape,dtype=int)
    correct=matches=top_hits=top_total=0
    for i,x in enumerate(views):
        for j in range(i):
            s=x@views[j].T
            p=posterior(s,.25)
            a=np.arange(n); b=p.argmax(1); rev=p.argmax(0)
            top_hits+=(truth[j,b]==truth[i]).sum()+(truth[i,rev]==truth[j]).sum()
            top_total+=2*n
            mutual=rev[b]==a
            confidence=p[a,b]
            # Fixed top-decile threshold over all queries, then enforce reciprocity.
            keep=mutual&(confidence>=np.quantile(confidence,.90))
            a,b=a[keep],b[keep]
            evidence[i,a]+=zrow(logits[j])[b];evidence[j,b]+=zrow(logits[i])[a]
            counts[i,a]+=1;counts[j,b]+=1
            correct+=int((truth[i,a]==truth[j,b]).sum());matches+=len(a)
    baseline=[posterior(l,.22) for l in logits]
    candidate=[p.copy() for p in baseline]
    for i,p in enumerate(candidate):
        ix=counts[i]>0
        revised=np.log(np.maximum(p[ix],1e-28))+1.5*evidence[i,ix]/counts[i,ix,None]
        vals=np.exp(revised-revised.max(1,keepdims=True))
        p[ix]=vals/vals.sum(1,keepdims=True)
    grouped=[]
    memo.path=OUT/f't1_pairs{f}.npz'
    for ps in (baseline,candidate):
        chosen=actions[np.stack([(p@util.T).argmax(1) for p in ps])]
        score=eval_ocf_closed_bank(chosen,truth,bank,memo,n_workers=5).reshape(truth.shape)
        grouped.append(np.take_along_axis(score,np.argsort(truth,axis=1),axis=1).mean(0))
    old,new=grouped
    r=dict(ocf=float(new.mean()),base=float(old.mean()),matches=matches,correct=correct,
           active=int((counts>0).sum()),queries=counts.size,top1=float(top_hits/top_total),
           **paired_sample_bootstrap_z(new,old,seed=76+f))
    (OUT/f't1_f{f}.json').write_text(json.dumps(r,indent=2))
    print('t1',f,r,flush=True)


if __name__=='__main__':
    from scripts.exp75_multiview import run,load_paths
    from scripts.exp75_render import run as render
    from siclink.exp28_krr_assign.baseline import load_block
    torch.set_num_threads(4)
    demo=load_block(load_paths().demo/'train/mice1/session1.npz',134)['X']
    x=np.resize(demo,(32,2,536)).astype('f')
    train_matcher([x,x],np.zeros((32,64,64),'B'),76)
    for f in range(6):
        (run if f<4 else render)(f,supervised=True)
