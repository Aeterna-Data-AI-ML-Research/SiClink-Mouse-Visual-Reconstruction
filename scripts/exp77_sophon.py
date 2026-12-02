"""SiClink SOPHON unit-attention adaptation for held-day glyph-contour retrieval."""
import sys,json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.utils.extmath import randomized_svd
from scripts.exp77_contour import OUT,targets
from scripts.exp76_t2 import (RUNS,load_paths,make_fold_splits,prepare_stimuli,read_recording,
    time_bank,evidence,add_evidence,posterior,ExactPairOCFMemo,eval_ocf_closed_bank,paired_sample_bootstrap_z,
    neural_features)
sys.path.insert(0,str(RUNS.parent/'third_party/neural-to-image-retrieval'))
from models.unit_transformer import UnitTransformerRetrievalEncoder


class UnitContour(nn.Module):
    def __init__(self,units,d):
        super().__init__()
        self.core=UnitTransformerRetrievalEncoder(proj_dim=d,d_model=64,mlp_hidden=1536,nhead=4,
                  num_layers=1,dim_feedforward=192,dropout=.15,pooling='attn',
                  use_region_self_attn=False,region_sa_layers=0)
        self.core.response_embedding=nn.Linear(4,64)
        self.identity=nn.Embedding(units,64)
        self.core.ccf_position_embedding.requires_grad_(False)
        self.core.region_embedding.requires_grad_(False)
        self.core.logit_scale.requires_grad_(False)

    def forward(self,x):
        ids=torch.arange(x.shape[1])
        if self.training:
            ids=ids[torch.randperm(len(ids))[:48]]
        t=self.core.token_norm(self.core.response_embedding(x[:,ids])+self.identity(ids)[None])
        t=self.core.encoder_norm(self.core.encoder(t))
        mask=torch.ones(t.shape[:2],dtype=torch.bool)
        return F.normalize(self.core.projector(self.core.pool(t,mask)))


def match(train,trial,pix,seed):
    torch.manual_seed(seed)
    t=targets(pix)
    t=(t-t.mean(0))/np.maximum(.02,t.std(0))
    u,s,_=randomized_svd(t,n_components=min(160,len(t)-1),random_state=77)
    gallery=F.normalize(torch.from_numpy(u*s**.5))
    def convert(x):
        z=neural_features(x).reshape(len(x),x.shape[1],x.shape[2],4)
        return torch.from_numpy((z-z.mean((0,1)))/np.maximum(z.std((0,1)),.12))
    src=[convert(x) for x in train]
    net=UnitContour(train[0].shape[2],gallery.shape[-1])
    assert sum(p.numel() for p in net.parameters() if p.requires_grad)>=300000
    opt=torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.02)
    for epoch in range(6):
        total=0.
        for x in src:
            for ids in torch.randperm(len(x)).split(96):
                h=net(x[ids].mean(1))
                logits=h@gallery.T*16
                loss=F.cross_entropy(logits,ids)
                opt.zero_grad();loss.backward();opt.step()
                total+=loss.item()
        if epoch in (0,5):print('SOPHON epoch',epoch+1,total,flush=True)
    net.eval()
    with torch.no_grad():
        q=convert(trial).mean(1)
        return torch.cat([net(v) for v in q.split(96)]) .numpy()@gallery.numpy().T


def run(f):
    root=load_paths().official
    img=np.load(root/'train/pictures.npz')['images']
    pix=((img>=128)*255).astype('B')
    sp=make_fold_splits(img,seed=0)[f];ids=sp.seen_targets
    assert (len(ids),len(sp.unseen_targets))==(2408,340)
    kernel,_=prepare_stimuli(pix[ids],pix[sp.unseen_targets])
    util=np.load(RUNS/'exp40_expected_utility'/f'utility_f{f}.npy',mmap_mode='r')
    entries=json.loads((root/'catalog.json').read_text())['blocks']
    memo=ExactPairOCFMemo(RUNS/'exp74_repeat_evidence'/f'pairs{f}.npz')
    memo.path=OUT/f't2_pairs{f}.npz'
    allrows=[]
    for m,mouse in enumerate(('mice1','mice2')):
        raw=[read_recording(root,next(e for e in entries if e['split']=='train' and
             (e['mouse'],e['session'])==(mouse,s)))[0][ids] for s in [*sp.train_sessions,sp.heldout_session]]
        tr=[x[:,:3] for x in raw[:3]]
        profiles=[x.reshape(-1,*x.shape[-2:]).mean(0) for x in tr]
        fit,days=zip(*(time_bank(x,p) for x,p in zip(tr,profiles)))
        q,y=time_bank(raw[-1],np.mean(profiles,0))
        logits=evidence(fit,days,q,y,kernel,tr,raw[-1],pix[ids],760+f*2+m)
        neural=match(tr,raw[-1],pix[ids],770+f*2+m)
        rows=[]
        for ls in (logits[1],neural,add_evidence(logits[1],neural,.10)):
            p=posterior(ls,.2)
            pred=ids[(p@util.T).argmax(1)]
            score=eval_ocf_closed_bank(pred,ids,pix,memo,n_workers=5)
            hit=(np.argpartition(p,-100,axis=1)[:,-100:]==np.arange(len(ids))[:,None]).any(1)
            rows.extend((score,hit))
        allrows.append(rows)
    raw=np.asarray(allrows)
    base,oldhit,ind,ihit,fused,fhit=raw.mean(0)
    reference=json.loads((RUNS/'exp76_supervised_match'/f't2_f{f}.json').read_text())
    np.testing.assert_allclose(base.mean(),reference['ocf'],atol=1e-5)
    result={}
    for name,a in [('control',base),('independent',ind),('fusion',fused),
                   ('oracle',np.maximum(raw[:,0],raw[:,2]).mean(0))]:
        result[name]=dict(ocf=float(a.mean()),**paired_sample_bootstrap_z(a,base,seed=77+f))
    result['retrieval']=dict(base=float(oldhit.mean()),independent=float(ihit.mean()),fusion=float(fhit.mean()),
                             unique_hits=int(((raw[:,3]>0)&(raw[:,1]==0)).sum()))
    np.savez_compressed(OUT/f't2_f{f}.npz',values=raw)
    (OUT/f't2_f{f}.json').write_text(json.dumps(result,indent=2))
    print(f,result,flush=True)


if __name__=='__main__':
    from siclink.exp28_krr_assign.baseline import load_block
    torch.set_num_threads(4)
    demo=load_block(load_paths().demo/'train/mice1/session1.npz',134,[(i,i+1) for i in range(25)])
    sample=np.resize(demo['X'],(5,2,134,25))
    net=UnitContour(134,160)
    assert net(torch.from_numpy(neural_features(sample)[:,0].reshape(5,134,4))).shape==(5,160)
    for f in range(4):run(f)
